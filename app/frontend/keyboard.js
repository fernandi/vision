// ── Phone keyboard: the field being typed in always stays in sight ─────────
// On a phone the keyboard covers the bottom of the screen without resizing the
// page. The landing cannot scroll (it fits the window), so its search block is
// lifted above the keyboard; anywhere else the field is scrolled into view.
// visualViewport gives the part of the page the keyboard leaves visible.

(() => {
    const vv = window.visualViewport;
    if (!vv || !matchMedia('(pointer: coarse)').matches) return;
    const MARGIN = 12;   // px between the field and the keyboard (or the top edge)
    const TYPING = 'input:not([type="checkbox"], [type="radio"], [type="range"], [type="file"]), textarea';
    let lifted = null;   // the landing block currently lifted

    function drop() {
        if (lifted) lifted.style.removeProperty('--kb-lift');
        lifted = null;
    }

    function update() {
        const el = document.activeElement;
        if (!el?.matches?.(TYPING)) { drop(); return; }
        const box = el.closest('.landing-search, .search-box') || el;
        const top = vv.offsetTop + MARGIN;
        const bottom = vv.offsetTop + vv.height - MARGIN;
        const block = box.closest('.landing-foot');
        if (block) {
            if (lifted && lifted !== block) drop();
            const shift = parseFloat(block.style.getPropertyValue('--kb-lift')) || 0;
            const r = box.getBoundingClientRect();
            const natTop = r.top + shift, natBottom = r.bottom + shift;   // where it sits unlifted
            const need = Math.max(0, Math.min(natBottom - bottom, natTop - top));
            block.style.setProperty('--kb-lift', `${Math.round(need)}px`);
            lifted = block;
            return;
        }
        const r = box.getBoundingClientRect();
        if (r.bottom > bottom || r.top < top) box.scrollIntoView({ block: 'center', behavior: 'smooth' });
    }

    let raf = 0;
    const schedule = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(update); };
    vv.addEventListener('resize', schedule);
    vv.addEventListener('scroll', schedule);
    document.addEventListener('focusin', () => { schedule(); setTimeout(schedule, 350); });   // the keyboard opens after focus
    document.addEventListener('focusout', () => setTimeout(schedule, 50));
})();
