// ============================================================
// iBola Chatbot, portfolio design system frontend
// Vanilla JS, markdown rendering, suggestions, SSE, feedback
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    // --- DOM ---
    const chatMain = document.getElementById('chat-main');
    const chatMessages = document.getElementById('chat-messages');
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const typingIndicator = document.getElementById('typing-indicator');
    const sendBtn = chatForm.querySelector('.send-btn');
    const themeToggle = document.getElementById('theme-toggle');
    const chatApp = document.getElementById('chat-app');
    const welcomeScreen = document.getElementById('welcome-screen');
    const suggestionsGrid = document.getElementById('suggestions-grid');
    const railSuggestions = document.getElementById('rail-suggestions');
    const modalOverlay = document.getElementById('modal-overlay');
    const modalIframe = document.getElementById('modal-iframe');
    const modalClose = document.getElementById('modal-close');

    // --- State ---
    const sessionId = `web-${crypto.randomUUID()}`;
    const isEmbedMode = document.documentElement.classList.contains('minimal');
    let chatEnded = false;
    let msgIndex = 0;
    let hasUserSent = false;
    let requestInFlight = false;

    // --- Analytics helper ---
    const trackEvent = (name, params) => {
        if (typeof gtag === 'function') gtag('event', name, params);
    };

    // --- Theme ---
    const applyTheme = (theme) => {
        const isDark = theme === 'dark';
        document.body.classList.toggle('dark-mode', isDark);
        if (themeToggle) {
            themeToggle.querySelector('.icon-sun').style.display = isDark ? 'block' : 'none';
            themeToggle.querySelector('.icon-moon').style.display = isDark ? 'none' : 'block';
        }
        localStorage.setItem('theme', theme);
    };

    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            const newTheme = document.body.classList.contains('dark-mode') ? 'light' : 'dark';
            applyTheme(newTheme);
            trackEvent('theme_toggle', { theme: newTheme });
        });
    }

    applyTheme(localStorage.getItem('theme') || 'light');

    // --- Helpers ---
    const scrollToBottom = () => {
        requestAnimationFrame(() => { chatMain.scrollTop = chatMain.scrollHeight; });
    };

    const showTyping = () => { typingIndicator.classList.add('visible'); scrollToBottom(); };
    const hideTyping = () => { typingIndicator.classList.remove('visible'); };

    // --- SVG icon builders (safe DOM, no innerHTML) ---
    const createSvg = (paths, size = 14) => {
        const NS = 'http://www.w3.org/2000/svg';
        const svg = document.createElementNS(NS, 'svg');
        svg.setAttribute('width', size);
        svg.setAttribute('height', size);
        svg.setAttribute('viewBox', '0 0 24 24');
        svg.setAttribute('fill', 'none');
        svg.setAttribute('stroke', 'currentColor');
        svg.setAttribute('stroke-width', '2');
        svg.setAttribute('stroke-linecap', 'round');
        svg.setAttribute('stroke-linejoin', 'round');
        svg.setAttribute('aria-hidden', 'true');
        paths.forEach(d => {
            const path = document.createElementNS(NS, 'path');
            path.setAttribute('d', d);
            svg.appendChild(path);
        });
        return svg;
    };

    const thumbUpIcon = () => createSvg([
        'M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3H14z',
        'M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3',
    ]);

    const thumbDownIcon = () => createSvg([
        'M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3H10z',
        'M17 2h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3',
    ]);

    const userIcon = () => createSvg([
        'M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2',
        'M12 3a4 4 0 1 0 0 8 4 4 0 0 0 0-8z',
    ], 16);

    // --- Safe Markdown Renderer (DOM-based, no innerHTML) ---
    const appendInlineMarkdown = (parent, text) => {
        const pattern = /(\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|\[(.+?)\]\((.+?)\))/g;
        let lastIndex = 0;
        let match;

        while ((match = pattern.exec(text)) !== null) {
            if (match.index > lastIndex) {
                parent.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
            }

            if (match[2]) {
                const strong = document.createElement('strong');
                strong.textContent = match[2];
                parent.appendChild(strong);
            } else if (match[3]) {
                const em = document.createElement('em');
                em.textContent = match[3];
                parent.appendChild(em);
            } else if (match[4]) {
                const code = document.createElement('code');
                code.textContent = match[4];
                parent.appendChild(code);
            } else if (match[5] && match[6]) {
                const a = document.createElement('a');
                a.textContent = match[5];
                a.href = match[6];
                a.target = '_blank';
                a.rel = 'noopener noreferrer';
                parent.appendChild(a);
            }

            lastIndex = match.index + match[0].length;
        }

        if (lastIndex < text.length) {
            parent.appendChild(document.createTextNode(text.slice(lastIndex)));
        }
    };

    const renderMarkdown = (text) => {
        const container = document.createElement('div');
        const blocks = text.split(/\n{2,}/);

        blocks.forEach(block => {
            block = block.trim();
            if (!block) return;

            // Code block
            if (block.startsWith('```')) {
                const pre = document.createElement('pre');
                const code = document.createElement('code');
                code.textContent = block.replace(/^```\w*\n?/, '').replace(/\n?```$/, '');
                pre.appendChild(code);
                container.appendChild(pre);
                return;
            }

            // Unordered list
            if (/^[-*] /.test(block)) {
                const ul = document.createElement('ul');
                block.split('\n').forEach(line => {
                    if (/^[-*]\s+/.test(line)) {
                        const li = document.createElement('li');
                        appendInlineMarkdown(li, line.replace(/^[-*]\s+/, ''));
                        ul.appendChild(li);
                    }
                });
                container.appendChild(ul);
                return;
            }

            // Ordered list
            if (/^\d+\.\s/.test(block)) {
                const ol = document.createElement('ol');
                block.split('\n').forEach(line => {
                    if (/^\d+\.\s+/.test(line)) {
                        const li = document.createElement('li');
                        appendInlineMarkdown(li, line.replace(/^\d+\.\s+/, ''));
                        ol.appendChild(li);
                    }
                });
                container.appendChild(ol);
                return;
            }

            // Paragraph (handle single newlines within block)
            block.split('\n').forEach(line => {
                const p = document.createElement('p');
                appendInlineMarkdown(p, line);
                container.appendChild(p);
            });
        });

        return container;
    };

    // --- Build feedback row (safe DOM) ---
    const createFeedbackRow = (idx, traceId) => {
        // Trace-level thumbs only make sense when the turn has a trace
        // (deterministic intents and cache hits carry no trace_id): rendering
        // them anyway would POST feedback that the backend 400s.
        if (!traceId) return document.createDocumentFragment();
        const fb = document.createElement('div');
        fb.classList.add('msg-feedback');
        fb.dataset.traceId = traceId;

        const upBtn = document.createElement('button');
        upBtn.classList.add('feedback-btn');
        upBtn.dataset.score = '1';
        upBtn.dataset.idx = idx;
        upBtn.setAttribute('aria-label', 'Good response');
        upBtn.title = 'Good response';
        upBtn.appendChild(thumbUpIcon());

        const downBtn = document.createElement('button');
        downBtn.classList.add('feedback-btn');
        downBtn.dataset.score = '0';
        downBtn.dataset.idx = idx;
        downBtn.setAttribute('aria-label', 'Bad response');
        downBtn.title = 'Bad response';
        downBtn.appendChild(thumbDownIcon());

        [upBtn, downBtn].forEach(btn => {
            btn.addEventListener('click', () => handleFeedback(btn, fb));
        });

        fb.appendChild(upBtn);
        fb.appendChild(downBtn);
        return fb;
    };

    // One-tap reason chips shown inline only after a thumbs-down (no modal,
    // no required text). Values must match the /feedback allow-list.
    const REASON_CHIPS = [
        ['wrong-info', 'Wrong info'],
        ['didnt-answer', "Didn't answer"],
        ['too-vague', 'Too vague'],
        ['not-relevant', 'Not relevant'],
    ];

    const postScore = async (scoreName, value, traceId, comment) => {
        try {
            await fetch('/feedback', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    score_name: scoreName,
                    value: value,
                    session_id: sessionId,
                    trace_id: traceId || null,
                    comment: comment || null,
                }),
            });
        } catch (e) { /* silent: feedback is best-effort */ }
    };

    const showReasonChips = (container, traceId) => {
        const wrap = document.createElement('div');
        wrap.classList.add('feedback-reasons');
        REASON_CHIPS.forEach(([val, label]) => {
            const chip = document.createElement('button');
            chip.classList.add('reason-chip');
            chip.textContent = label;
            chip.addEventListener('click', () => {
                postScore('user-thumbs-reason', val, traceId);
                while (container.firstChild) container.removeChild(container.firstChild);
                const thanks = document.createElement('span');
                thanks.classList.add('feedback-thanks');
                thanks.textContent = 'Thanks for your feedback';
                container.appendChild(thanks);
            });
            wrap.appendChild(chip);
        });
        container.appendChild(wrap);
    };

    // --- Create message row with avatar ---
    const createMessageRow = (sender) => {
        const row = document.createElement('div');
        row.classList.add('msg-row', `msg-row--${sender}`);

        const avatar = document.createElement('div');
        avatar.classList.add('msg-avatar');

        if (sender === 'bot') {
            const img = document.createElement('img');
            img.src = '/static/logo.svg';
            img.alt = 'iBola';
            img.width = 28;
            img.height = 28;
            avatar.appendChild(img);
        } else {
            avatar.classList.add('msg-avatar--user');
            avatar.appendChild(userIcon());
        }
        row.appendChild(avatar);

        const content = document.createElement('div');
        content.classList.add('msg-content');
        row.appendChild(content);

        return { row, content };
    };

    // --- Hide welcome screen ---
    const hideWelcomeScreen = () => {
        if (welcomeScreen) {
            welcomeScreen.style.display = 'none';
        }
    };

    // --- Message Rendering ---
    const addMessage = (text, sender, opts = {}) => {
        if (sender === 'user' && !hasUserSent) {
            hasUserSent = true;
            hideWelcomeScreen();
            trackEvent('chat_started', { session_id: sessionId, is_embed: isEmbedMode });
        }

        const { row, content } = createMessageRow(sender);

        if (sender === 'bot' && !opts.plain) {
            content.appendChild(renderMarkdown(text));
        } else {
            content.textContent = text;
        }

        if (sender === 'bot' && !opts.noFeedback) {
            content.appendChild(createFeedbackRow(msgIndex++, opts.traceId));
        }

        chatMessages.insertBefore(row, typingIndicator);
        scrollToBottom();
        return content;
    };

    // Display the completed, verified answer without a second artificial delay.
    const typeMessage = (text, sender = 'bot', opts = {}) => {
        hideTyping();
        return Promise.resolve(addMessage(text, sender, opts));
    };

    // --- Feedback ---
    const handleFeedback = async (btn, container) => {
        const score = parseFloat(btn.dataset.score);
        const traceId = container.dataset.traceId || null;

        container.querySelectorAll('.feedback-btn').forEach(b => {
            b.classList.remove('active');
            b.disabled = true;
        });
        btn.classList.add('active');
        trackEvent('feedback_given', {
            session_id: sessionId,
            type: score > 0 ? 'thumbs_up' : 'thumbs_down',
        });

        // Explicit BOOLEAN thumbs score attached to this turn's trace
        postScore('user-thumbs', score, traceId);

        if (score > 0) {
            setTimeout(() => {
                while (container.firstChild) container.removeChild(container.firstChild);
                const thanks = document.createElement('span');
                thanks.classList.add('feedback-thanks');
                thanks.textContent = 'Thanks for your feedback';
                container.appendChild(thanks);
            }, 600);
        } else {
            // Thumbs-down: reveal reason chips inline for a one-tap reason
            showReasonChips(container, traceId);
        }
    };

    // --- Optional first-hand context, separate from contact/lead capture ---
    const renderContextualHandoff = (action, answerContent) => {
        if (!answerContent || action.version !== 1 || !Array.isArray(action.links) || action.links.length !== 2) return;
        if (!['heading', 'description', 'dismiss_text'].every(key => typeof action[key] === 'string' && action[key].length <= 240)) return;
        const storageKey = 'ibola.contextual-handoff.v1';
        try { if (sessionStorage.getItem(storageKey)) return; } catch (_) { return; }
        const kinds = new Set();
        for (const link of action.links) {
            if (kinds.has(link.kind) || !['email', 'booking'].includes(link.kind)) return;
            if (typeof link.text !== 'string' || typeof link.description !== 'string' || typeof link.url !== 'string') return;
            kinds.add(link.kind);
            try {
                const url = new URL(link.url);
                if (link.kind === 'email' && (url.protocol !== 'mailto:' || !/^[^@\s?&#]+@[^@\s?&#]+\.[^@\s?&#]+$/.test(decodeURIComponent(url.pathname)))) return;
                if (link.kind === 'booking' && (url.protocol !== 'https:' || url.hostname !== 'calendar.app.google' || url.username || url.password || (url.port && url.port !== '443'))) return;
            } catch (_) { return; }
        }
        // Persist before displaying: storage failure must not create repeated offers.
        try { sessionStorage.setItem(storageKey, 'shown'); } catch (_) { return; }
        const card = document.createElement('div');
        card.className = 'contextual-handoff';
        card.setAttribute('role', 'group');
        card.setAttribute('aria-label', action.heading);
        const heading = document.createElement('strong');
        heading.className = 'handoff-heading';
        heading.textContent = action.heading;
        const description = document.createElement('p');
        description.className = 'handoff-description';
        description.textContent = action.description;
        const links = document.createElement('div');
        links.className = 'handoff-links';
        action.links.forEach(link => {
            const anchor = document.createElement('a');
            anchor.className = 'handoff-link';
            anchor.href = link.url;
            anchor.title = link.description;
            anchor.textContent = link.text;
            if (link.kind === 'booking') {
                anchor.target = '_blank';
                anchor.rel = 'noopener noreferrer';
            }
            anchor.appendChild(createSvg(['M7 17L17 7', 'M7 7h10v10'], 13));
            links.appendChild(anchor);
        });
        const dismiss = document.createElement('button');
        dismiss.type = 'button';
        dismiss.className = 'handoff-dismiss';
        dismiss.textContent = action.dismiss_text;
        dismiss.addEventListener('click', () => {
            try { sessionStorage.setItem(storageKey, 'dismissed'); } catch (_) { /* already marked shown */ }
            card.remove();
        });
        links.appendChild(dismiss);
        card.appendChild(heading);
        card.appendChild(description);
        card.appendChild(links);
        answerContent.appendChild(card);
    };

    // --- Action Buttons ---
    const addActionButtons = (actions, answerContent) => {
        actions.filter(action => action.type === 'contextual_handoff').forEach(action => renderContextualHandoff(action, answerContent));
        actions = actions.filter(action => action.type !== 'contextual_handoff');
        if (!actions.length) return;
        const group = document.createElement('div');
        group.classList.add('action-group');

        const icons = {
            contact_email: '\u2709\uFE0F',
            contact_booking: '\uD83D\uDCC5',
        };

        actions.forEach(action => {
            const btn = document.createElement('button');
            btn.classList.add('action-btn');
            if (action.primary) btn.classList.add('action-btn--primary');
            const icon = icons[action.type] || '';
            btn.textContent = icon ? `${icon}  ${action.text}` : action.text;
            btn.title = action.description || '';

            btn.addEventListener('click', () => {
                trackEvent('action_button_clicked', {
                    action_type: action.type,
                    action_text: action.text,
                    session_id: sessionId,
                });
                if (action.type === 'contact_booking') {
                    window.open(action.url, 'booking', 'width=600,height=700,scrollbars=yes');
                    sendContactAlert('booking_request', action.session_id, action.chat_history);
                } else if (action.type === 'contact_email') {
                    window.open(action.url, '_blank');
                    sendContactAlert('email_request', action.session_id, action.chat_history);
                } else if (action.type === 'request_resume') {
                    window.open(action.url, '_blank', 'noopener');
                }
            });

            group.appendChild(btn);
        });

        chatMessages.insertBefore(group, typingIndicator);
        scrollToBottom();
    };

    // --- Contact Alert ---
    const sendContactAlert = async (type, sid, history) => {
        try {
            await fetch('/contact-alert', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    contact_type: type,
                    session_id: sid || sessionId,
                    chat_history: history || [],
                    timestamp: new Date().toISOString(),
                }),
            });
        } catch (e) { /* silent */ }
    };

    // --- End Chat ---
    // Session-end CSAT (😞😐🙂), shown once for meaningful sessions only
    // (>=2 user exchanges), never on every visit. Attaches at session level.
    let csatShown = false;
    const maybeShowCsat = () => {
        if (csatShown || msgIndex < 2) return;
        csatShown = true;
        const wrap = document.createElement('div');
        wrap.classList.add('csat-row');
        const label = document.createElement('span');
        label.classList.add('csat-label');
        label.textContent = 'How was this chat?';
        wrap.appendChild(label);
        [['1', '😞'], ['2', '😐'], ['3', '🙂']].forEach(
            ([val, emoji]) => {
                const b = document.createElement('button');
                b.classList.add('csat-btn');
                b.textContent = emoji;
                b.setAttribute('aria-label', `Rating ${val} of 3`);
                b.addEventListener('click', () => {
                    postScore('session-csat', val, null);
                    wrap.querySelectorAll('.csat-btn').forEach(x => (x.disabled = true));
                    b.classList.add('active');
                    label.textContent = 'Thanks!';
                });
                wrap.appendChild(b);
            }
        );
        chatMessages.insertBefore(wrap, typingIndicator);
        scrollToBottom();
    };

    const endChat = () => {
        if (chatEnded) return;
        chatEnded = true;
        chatApp.classList.add('chat-ended');
        userInput.disabled = true;
        userInput.placeholder = 'Chat ended';
        sendBtn.disabled = true;
        trackEvent('chat_ended', { session_id: sessionId });
        maybeShowCsat();
    };

    // --- Session inactivity ---
    const SESSION_IDLE_MS = 5 * 60 * 1000;
    const ACTIVITY_INTERVAL_MS = 60 * 1000;
    let idleDeadline = Date.now() + SESSION_IDLE_MS;
    let idleTimer = null;
    let activityTimer = null;
    let lastActivitySent = Date.now();
    let pendingActivity = false;
    let idleClosed = false;

    const parentOrigin = (() => {
        try {
            const url = new URL(document.referrer);
            const host = url.hostname;
            if ((url.protocol === 'https:' && (host === 'bolablg.com' || host.endsWith('.bolablg.com'))) ||
                (url.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(host))) return url.origin;
        } catch (_) { /* A standalone page has no parent origin. */ }
        return null;
    })();

    const closeIdleChat = () => {
        if (idleClosed) return;
        idleClosed = true;
        clearTimeout(idleTimer);
        clearTimeout(activityTimer);
        pendingActivity = false;
        endChat();
        addMessage('Chat closed after 5 minutes of inactivity.', 'bot', { noFeedback: true });
        const restart = document.createElement('button');
        restart.type = 'button';
        restart.className = 'action-btn';
        restart.textContent = 'Start a new chat';
        restart.addEventListener('click', () => window.location.reload());
        chatMessages.insertBefore(restart, typingIndicator);
        if (isEmbedMode && parentOrigin) {
            window.parent.postMessage({ type: 'ibola:session-idle' }, parentOrigin);
        }
    };

    const checkSessionIdle = () => {
        if (idleClosed) return true;
        if (!requestInFlight && Date.now() >= idleDeadline) closeIdleChat();
        return idleClosed;
    };

    const armIdleTimer = () => {
        clearTimeout(idleTimer);
        if (!idleClosed && !requestInFlight) {
            idleTimer = setTimeout(checkSessionIdle, Math.max(0, idleDeadline - Date.now()));
        }
    };

    const sendPendingActivity = async () => {
        activityTimer = null;
        if (!pendingActivity || !hasUserSent || requestInFlight || checkSessionIdle()) return;
        pendingActivity = false;
        lastActivitySent = Date.now();
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 5000);
        try {
            await fetch('/session/activity', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId, remaining_ms: Math.max(1, idleDeadline - Date.now()) }),
                signal: controller.signal,
            });
        } catch (_) { /* Closure and server expiry do not depend on this request. */ }
        finally { clearTimeout(timeout); }
    };

    const noteSessionActivity = (event) => {
        if (!event.isTrusted || checkSessionIdle()) return;
        idleDeadline = Date.now() + SESSION_IDLE_MS;
        armIdleTimer();
        if (!hasUserSent || requestInFlight || chatEnded) return;
        pendingActivity = true;
        if (activityTimer === null) {
            const delay = Math.max(0, lastActivitySent + ACTIVITY_INTERVAL_MS - Date.now());
            activityTimer = setTimeout(sendPendingActivity, delay);
        }
    };

    // Wheel and touch gestures count, programmatic scrollToBottom does not.
    for (const name of ['input', 'keydown', 'pointerdown', 'wheel', 'touchmove']) {
        chatApp.addEventListener(name, noteSessionActivity, { passive: true });
    }
    document.addEventListener('visibilitychange', checkSessionIdle);
    window.addEventListener('pageshow', checkSessionIdle);
    window.addEventListener('focus', checkSessionIdle);
    window.addEventListener('message', (event) => {
        if (event.source === window.parent && event.origin === parentOrigin && event.data?.type === 'ibola:panel-opened') checkSessionIdle();
    });
    armIdleTimer();

    // --- Textarea Auto-Grow ---
    userInput.addEventListener('input', () => {
        userInput.style.height = 'auto';
        userInput.style.height = Math.min(userInput.scrollHeight, 200) + 'px';
    });

    userInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            chatForm.dispatchEvent(new Event('submit', { cancelable: true }));
        }
    });

    // --- Form Submit ---
    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = userInput.value.trim();
        if (checkSessionIdle() || !text || chatEnded || requestInFlight) return;
        requestInFlight = true;
        clearTimeout(idleTimer);
        clearTimeout(activityTimer);
        activityTimer = null;
        pendingActivity = false;
        const controller = new AbortController();
        const requestTimeout = setTimeout(() => controller.abort(), 90000);
        let responseCompleted = false;
        sendBtn.disabled = true;

        addMessage(text, 'user', { plain: true });
        userInput.value = '';
        userInput.style.height = 'auto';
        showTyping();
        trackEvent('message_sent', {
            message_length: text.length,
            session_id: sessionId,
            is_embed: isEmbedMode,
        });

        try {
            const res = await fetch('/ask-agentic', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: controller.signal,
                body: JSON.stringify({
                    user_input: text,
                    session_id: sessionId,
                    user_language: 'en',
                    stream: false,
                }),
            });

            hideTyping();

            if (res.ok) {
                const data = await res.json();
                if (idleClosed) return;
                responseCompleted = true;
                // Retain the rated turn's trace_id so feedback attaches to it
                const answerContent = data.answer ? await typeMessage(data.answer, 'bot', { traceId: data.trace_id }) : null;
                if (data.actions && data.actions.length > 0) addActionButtons(data.actions, answerContent);
                if (data.should_end_chat && !chatEnded) endChat();
                trackEvent('bot_response', {
                    intent: data.intent || 'unknown',
                    has_actions: !!(data.actions && data.actions.length > 0),
                    session_id: sessionId,
                });
            } else {
                addMessage('Something went wrong. Please try again.', 'bot', { noFeedback: true });
                trackEvent('bot_error', { status: res.status });
            }
        } catch (err) {
            hideTyping();
            addMessage('Connection error. Please check your internet and try again.', 'bot', { noFeedback: true });
            trackEvent('bot_error', { error: 'network' });
        } finally {
            clearTimeout(requestTimeout);
            requestInFlight = false;
            if (responseCompleted) {
                idleDeadline = Date.now() + SESSION_IDLE_MS;
                lastActivitySent = Date.now();
            }
            checkSessionIdle();
            armIdleTimer();
            sendBtn.disabled = chatEnded;
        }
    });

    // --- Modal ---
    if (modalClose) {
        modalClose.addEventListener('click', () => {
            modalOverlay.classList.remove('visible');
            modalIframe.src = '';
        });
    }
    if (modalOverlay) {
        modalOverlay.addEventListener('click', (e) => {
            if (e.target === modalOverlay) {
                modalOverlay.classList.remove('visible');
                modalIframe.src = '';
            }
        });
    }

    // --- Suggestion Cards ---
    const suggestions = [
        "What are Bolaji's key skills?",
        "Tell me about his work experience",
        "What is his educational background?",
        "How can I contact Bolaji?",
    ];

    const welcomeTexts = {
        title: "How can I help you?",
        subtitle: "Ask me anything about Bolaji's professional life",
    };

    const askSuggestion = (text) => {
        trackEvent('suggestion_clicked', { suggestion_text: text });
        userInput.value = text;
        chatForm.dispatchEvent(new Event('submit', { cancelable: true }));
    };

    const renderSuggestions = () => {
        const items = suggestions;

        // Welcome-card grid (shown on mobile / narrow viewports).
        if (suggestionsGrid) {
            while (suggestionsGrid.firstChild) suggestionsGrid.removeChild(suggestionsGrid.firstChild);
            items.forEach(text => {
                const btn = document.createElement('button');
                btn.classList.add('suggestion-card');
                btn.textContent = text;
                btn.addEventListener('click', () => askSuggestion(text));
                suggestionsGrid.appendChild(btn);
            });
        }

        // Left-rail editorial list (shown on desktop >=1100px).
        if (railSuggestions) {
            while (railSuggestions.firstChild) railSuggestions.removeChild(railSuggestions.firstChild);
            items.forEach(text => {
                const li = document.createElement('li');
                const btn = document.createElement('button');
                btn.classList.add('rail-suggestion');
                btn.textContent = text;
                btn.addEventListener('click', () => askSuggestion(text));
                li.appendChild(btn);
                railSuggestions.appendChild(li);
            });
        }

        // Update welcome text
        const texts = welcomeTexts;
        const titleEl = document.getElementById('welcome-title');
        const subtitleEl = document.getElementById('welcome-subtitle');
        if (titleEl) titleEl.textContent = texts.title;
        if (subtitleEl) subtitleEl.textContent = texts.subtitle;
    };

    // --- Rotating profile quotes ---
    // Short verifiable quotes cut from the bolablg.com canon. Shown in the left
    // and right desktop rails (a different quote in each) and, on mobile where
    // the rails are hidden, in the welcome card. Rotates slowly. No-op in embed.
    const QUOTE_INTERVAL_MS = 150000; // 150s per the owner's pacing
    let quoteTimer = null;

    const initQuotes = async () => {
        // Quotes live only in the desktop rails (never the central column).
        // Each target rotates independently via its own offset into the list.
        const targets = [
            { wrap: document.getElementById('rail-quote-left'), text: document.getElementById('rail-quote-left-text'), offset: 0 },
            { wrap: document.getElementById('rail-quote-right'), text: document.getElementById('rail-quote-right-text'), offset: 0 },
        ].filter(t => t.wrap && t.text);
        if (!targets.length) return;

        let list = [];
        try {
            const res = await fetch('/static/quotes.json');
            if (!res.ok) return;
            const data = await res.json();
            list = (data.en || []).slice();
        } catch (err) {
            return;
        }
        if (!list.length) return;

        // Fisher-Yates shuffle so the order differs each visit.
        for (let i = list.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [list[i], list[j]] = [list[j], list[i]];
        }
        // Offset the right rail by half the list so left and right differ.
        const right = targets.find(t => t.wrap.id === 'rail-quote-right');
        if (right && list.length > 1) right.offset = Math.floor(list.length / 2);

        let idx = 0;
        const show = () => {
            targets.forEach(t => {
                t.text.style.opacity = '0';
                setTimeout(() => {
                    t.text.textContent = list[(idx + t.offset) % list.length];
                    t.wrap.hidden = false;
                    t.text.style.opacity = '1';
                }, 400);
            });
            idx += 1;
        };
        show();
        quoteTimer = setInterval(show, QUOTE_INTERVAL_MS);
    };

    // --- Rotating writing CTA (left rail) ---
    // Bolaji's writing titles as read-CTAs, rotating like the quotes. Links to
    // the actual posts on blog.bolablg.com. No-op in embed (no rail).
    const initPosts = async () => {
        const wrap = document.getElementById('rail-post');
        const title = document.getElementById('rail-post-title');
        if (!wrap || !title) return;
        let list = [];
        try {
            const res = await fetch('/static/posts.json');
            if (!res.ok) return;
            const data = await res.json();
            list = (data.posts || []).slice();
        } catch (err) {
            return;
        }
        if (!list.length) return;
        for (let i = list.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [list[i], list[j]] = [list[j], list[i]];
        }
        let idx = 0;
        const show = () => {
            title.style.opacity = '0';
            setTimeout(() => {
                const post = list[idx % list.length];
                title.textContent = post.title;
                if (post.url) wrap.href = post.url;
                wrap.hidden = false;
                title.style.opacity = '1';
                idx += 1;
            }, 400);
        };
        show();
        setInterval(show, QUOTE_INTERVAL_MS);
    };

    // --- Rotating "Try it" CTA (right rail) ---
    // Cycles between Bolaji's shippable things (the Benin salary calculator and the
    // uDownloader PyPI package), one at a time on the 150s cadence.
    const initTryit = () => {
        const wrap = document.getElementById('rail-tryit');
        const title = document.getElementById('rail-tryit-title');
        const cta = document.getElementById('rail-tryit-cta');
        const img = document.getElementById('rail-tryit-img');
        if (!wrap || !title) return;
        const list = [
            {
                title: 'Benin gross-to-net salary calculator',
                url: 'https://app.bolablg.com/salaire_benin',
                cta: 'Test the app',
                image: 'https://app.bolablg.com/images/salaire_benin.png',
            },
            {
                title: 'uDownloader, a Python package',
                url: 'https://pypi.org/project/uDownloader/',
                cta: 'Try on PyPI',
                image: 'https://files.bolablg.com/images/uDownloader-Logo.png',
            },
        ];
        for (let i = list.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [list[i], list[j]] = [list[j], list[i]];
        }
        let idx = 0;
        const show = () => {
            title.style.opacity = '0';
            if (cta) cta.style.opacity = '0';
            if (img) img.style.opacity = '0';
            setTimeout(() => {
                const item = list[idx % list.length];
                title.textContent = item.title;
                wrap.href = item.url;
                if (cta) cta.textContent = item.cta;
                if (img) { img.src = item.image; img.alt = item.title; }
                wrap.hidden = false;
                title.style.opacity = '1';
                if (cta) cta.style.opacity = '1';
                if (img) img.style.opacity = '1';
                idx += 1;
            }, 400);
        };
        show();
        setInterval(show, QUOTE_INTERVAL_MS);
    };

    // --- Init ---
    const init = async () => {
        userInput.placeholder = "Ask about Bolaji\u2019s professional life\u2026";

        if (isEmbedMode) {
            await new Promise(r => setTimeout(r, 400));
            await typeMessage(
                "Hello! I\u2019m iBola, Bolaji\u2019s AI assistant. Ask me about his professional life.",
                'bot', { noFeedback: true }
            );
        } else {
            renderSuggestions();
            initQuotes();
            initPosts();
            initTryit();
        }

        userInput.focus();
    };

    init();
});
