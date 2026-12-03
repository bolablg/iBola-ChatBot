const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/embed.js', 'utf8');
class Element {
    constructor(tag) {
        this.tag = tag; this.children = []; this.handlers = {}; this.attrs = {};
        this.style = {setProperty() {}, removeProperty() {}};
        this.classList = {toggle: (name, value) => {this[name] = value;}};
        this.contentWindow = {postMessage: (...args) => {this.posted = args;}};
    }
    setAttribute(name, value) {this.attrs[name] = value;}
    appendChild(child) {child.parent = this; this.children.push(child);}
    addEventListener(name, fn) {this.handlers[name] = fn;}
    remove() {this.parent.children = this.parent.children.filter(child => child !== this);}
    focus() {this.focused = true;}
    getBoundingClientRect() {return {top: 700, bottom: 756, left: 1000, right: 1056};}
}
function harness(hostname = 'www.bolablg.com') {
    const handlers = {}, head = new Element('head'), body = new Element('body');
    const state = {URL, console, setTimeout, document: {
        currentScript: {dataset: {}}, head, body, createElement: tag => new Element(tag), createElementNS: (_ns, tag) => new Element(tag),
    }, window: {
        location: {hostname, href: 'https://' + hostname + '/'}, innerHeight: 800, innerWidth: 1100,
        addEventListener(name, fn) {handlers[name] = fn;},
    }};
    vm.runInNewContext(source, state);
    const wrapper = body.children[0];
    return {handlers, wrapper, trigger: wrapper?.children[0], panel: wrapper?.children[1]};
}
const h = harness(); h.trigger.handlers.click();
let frame = h.panel.children[0];
assert.equal(h.trigger.attrs['aria-expanded'], 'true');
assert.equal(frame.src, 'https://chat.bolablg.com/?embed=true');
const original = frame;
for (const event of [
    {origin: 'https://evilbolablg.com', source: frame.contentWindow, data: {type: 'ibola:session-idle'}},
    {origin: 'https://chat.bolablg.com', source: {}, data: {type: 'ibola:session-idle'}},
    {origin: 'https://chat.bolablg.com', source: frame.contentWindow, data: {type: 'other'}},
]) h.handlers.message(event);
assert.equal(h.trigger.attrs['aria-expanded'], 'true', 'Forged messages do not close the panel');
const idle = {origin: 'https://chat.bolablg.com', source: original.contentWindow, data: {type: 'ibola:session-idle'}};
h.handlers.message(idle);
assert.equal(h.trigger.attrs['aria-expanded'], 'false'); assert.equal(h.panel.inert, true);
assert.equal(h.trigger.focused, true);
frame = h.panel.children[0]; assert.notEqual(frame, original, 'Timeout replaces the iframe window');
assert.equal(frame.src, undefined, 'The next session is lazy-loaded');
h.trigger.handlers.click(); assert.equal(h.trigger.attrs['aria-expanded'], 'true');
h.handlers.message(idle); assert.equal(h.trigger.attrs['aria-expanded'], 'true', 'Stale duplicate cannot close a new session');
h.trigger.handlers.click(); h.trigger.handlers.click();
assert.equal(frame.posted[0].type, 'ibola:panel-opened', 'Retained hidden frames check expiry when reopened');
assert.equal(frame.posted[1], 'https://chat.bolablg.com');
assert.equal(harness('evilbolablg.com').wrapper, undefined, 'Domain suffix impersonation is rejected');
console.log('Embedded idle closure, isolation and reopening passed');
