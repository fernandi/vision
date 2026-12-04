// ── About page (?about) ─────────────────────────────────────────────────────
// Who made Glane and what powers it, above a grid of gleaners (the name's origin).
// Opened by the button always at the bottom right (index.html, #about-btn).
// Loaded after app.js, whose globals it uses.

const About = (() => {
    const QUERY = 'gleaners gathering ears of wheat in a field after the harvest';
    let saved = null;   // results + URL to restore on leaving

    function render() {
        const gen = renderGen;
        results.request = { query: QUERY, page_size: PAGE_SIZE, diversity: 0.3, combination_mode: 'purified' };
        results.offset = 0;
        results.hasMore = true;
        results.items = [];
        mainGrid.skeleton(14);
        loadPage(gen);
    }

    // historyMode: 'push' (button), 'replace' (arriving on ?about), 'none' (back/forward).
    function open(historyMode = 'push') {
        if (view === 'about') return;
        closeMenu();
        saved = { request: results.request, offset: results.offset, hasMore: results.hasMore,
                  items: results.items, url: new URLSearchParams(location.search).has('about') ? '' : location.search };
        if (historyMode === 'push') Nav.push({ view: 'about' }, '?about');
        else if (historyMode === 'replace') Nav.replace({ view: 'about' }, '?about');
        showView('about');
        render();
    }

    // Puts back the search the About page covered (called by showView on leaving).
    function leave() {
        if (!saved) return;
        Object.assign(results, { request: saved.request, offset: saved.offset, hasMore: saved.hasMore, items: saved.items });
        saved = null;
    }

    function close() {
        if (view !== 'about') return;
        if (Nav.canGoBack && history.state?.view === 'about') { history.back(); return; }
        const url = saved?.url || location.pathname;
        leave();
        Nav.replace({ view: results.request ? 'results' : 'empty' }, url);
        if (results.request) backToResults();
        else showView('empty');
    }

    $('about-close').addEventListener('click', close);
    $('about-btn').addEventListener('click', () => (view === 'about' ? close() : open()));
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && view === 'about' && !dialog.open && !lightbox.classList.contains('is-open')) close();
    });

    if (new URLSearchParams(location.search).has('about')) open('replace');

    return { open, close, leave };
})();
