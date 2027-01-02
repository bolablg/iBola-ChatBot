const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync('static/script.js', 'utf8');
const extract = (start, end) => source.slice(source.indexOf(start), source.indexOf(end, source.indexOf(start)));
const IDLE = 300000;
function harness({referrer = 'https://www.bolablg.com/', sent = true} = {}) {
    let now = 0, next = 0;
    const timers = new Map(), handlers = {}, gestures = {}, requests = [], messages = [], posted = [];
    const parent = {postMessage(...args) {posted.push(args);}};
    const state = {
        Date: {now: () => now}, URL, AbortController, Promise, JSON,
        setTimeout(fn, delay) {const key = ++next; timers.set(key, {fn, at: now + delay}); return key;},
        clearTimeout(key) {timers.delete(key);},
        isEmbedMode: true, hasUserSent: sent, chatEnded: false, requestInFlight: false,
        sessionId: 'web-fictional', sendBtn: {}, userInput: {value: 'Question', style: {}},
        chatForm: {addEventListener(name, fn) {handlers[name] = fn;}},
        chatApp: {addEventListener(name, fn) {gestures[name] = fn;}},
        chatMessages: {insertBefore() {}}, typingIndicator: {},
        document: {referrer, addEventListener(name, fn) {handlers[name] = fn;}, createElement() {return {addEventListener() {}};}},
        window: {parent, location: {reload() {}}, addEventListener(name, fn) {handlers[name] = fn;}},
        endChat() {state.chatEnded = true;},
        addMessage(text) {messages.push(text);}, typeMessage() {}, hideTyping() {}, showTyping() {}, trackEvent() {}, addActionButtons() {},
        fetch(url, options) {requests.push({url, options}); return Promise.resolve({ok: true, json: async () => ({answer: 'Saved answer'})});},
    };
    vm.createContext(state);
    vm.runInContext(extract('    // --- Session inactivity ---', '    // --- Textarea Auto-Grow ---') +
        '\nthis.check = checkSessionIdle; this.activity = noteSessionActivity; this.closed = () => idleClosed;', state);
    vm.runInContext(extract("    chatForm.addEventListener('submit'", '    // --- Modal ---'), state);
    const tick = (ms) => {
        const target = now + ms;
        while (true) {
            const due = [...timers].filter(([, v]) => v.at <= target).sort((a, b) => a[1].at - b[1].at)[0];
            if (!due) break;
            now = due[1].at; timers.delete(due[0]); due[1].fn();
        }
        now = target;
    };
    return {state, handlers, gestures, requests, messages, posted, tick, jump(ms) {now += ms;}};
}
(async () => {
    let h = harness({sent: false});
    h.tick(IDLE - 1); assert.equal(h.state.closed(), false);
    h.tick(1); assert.equal(h.state.closed(), true);
    assert.equal(h.messages.at(-1), 'Chat closed after 5 minutes of inactivity.');
    assert.equal(h.posted[0][1], 'https://www.bolablg.com');
    h.state.check(); assert.equal(h.posted.length, 1, 'Expiry is idempotent');

    h = harness(); h.tick(240000); h.gestures.input({isTrusted: true}); h.tick(0);
    await Promise.resolve();
    assert.equal(h.requests.length, 1);
    assert.equal(h.requests[0].url, '/session/activity');
    assert.equal(JSON.parse(h.requests[0].options.body).remaining_ms, IDLE);
    h.tick(1000); h.gestures.wheel({isTrusted: true}); h.tick(59000);
    assert.equal(h.requests.length, 2, 'One trailing request reflects activity inside the throttle window');
    const remaining = JSON.parse(h.requests[1].options.body).remaining_ms;
    assert.equal(remaining, IDLE - 59000, 'Trailing sends preserve the actual last-activity deadline');
    h.tick(60000); assert.equal(h.requests.length, 2, 'Passive time creates no heartbeat');
    assert.equal(h.gestures.scroll, undefined, 'Programmatic scroll events never reset the timer');
    h.tick(181000); assert.equal(h.state.closed(), true);

    h = harness(); h.jump(IDLE); h.gestures.keydown({isTrusted: true});
    assert.equal(h.state.closed(), true, 'An expired gesture cannot revive the conversation');
    h = harness(); h.tick(240000); h.gestures.input({isTrusted: false}); h.tick(60000);
    assert.equal(h.state.closed(), true, 'Synthetic input cannot keep a session alive');
    for (const name of ['visibilitychange', 'pageshow', 'focus']) {
        h = harness(); h.tick(100000); h.handlers[name](); h.jump(200000); h.handlers[name]();
        assert.equal(h.state.closed(), true, name + ' checks expiry without resetting it');
    }
    h = harness({referrer: 'https://evilbolablg.com/'}); h.tick(IDLE);
    assert.equal(h.posted.length, 0, 'Disallowed referrers never receive a message');

    h = harness(); h.tick(290000);
    let resolve;
    h.state.fetch = () => new Promise(done => {resolve = done;});
    const success = h.handlers.submit({preventDefault() {}});
    h.tick(20000); assert.equal(h.state.closed(), false, 'An in-flight response suspends expiry');
    resolve({ok: true, json: async () => ({answer: 'Saved'})}); await success;
    h.tick(IDLE - 1); assert.equal(h.state.closed(), false); h.tick(1); assert.equal(h.state.closed(), true);
    for (const mode of ['http', 'network', 'json', 'hung']) {
        h = harness(); h.tick(240000);
        h.state.fetch = (_url, options) => {
            if (mode === 'network') return Promise.reject(new Error('offline'));
            if (mode === 'hung') return new Promise((_resolve, reject) => options.signal.addEventListener('abort', () => reject(new Error('aborted'))));
            return Promise.resolve({ok: mode !== 'http', status: 503, json: async () => {throw new Error('bad json');}});
        };
        const task = h.handlers.submit({preventDefault() {}});
        if (mode === 'hung') h.tick(90000);
        await task;
        if (mode !== 'hung') h.tick(60000);
        assert.equal(h.state.closed(), true, mode + ' must release suspension and preserve the original deadline');
    }
    h = harness(); h.jump(IDLE); await h.handlers.submit({preventDefault() {}});
    assert.equal(h.requests.length, 0, 'Expired submit cannot send another question');
    console.log('Five-minute session lifecycle passed');
})().catch(error => {console.error(error); process.exitCode = 1;});
