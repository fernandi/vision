// Developer panel: type "/dev" in a search bar to open or close it (remembered on this browser).
// It tunes how results are grouped and varied, for this browser only: while it is open and
// "Appliquer" is on, its values go with every search (`tuning`), and the server clamps them
// (search_engine.py, TUNING_LIMITS). Closing the panel brings back the site's normal behaviour.
//
// Comparison with the site: each slider shows the site's own value as a notch, the gap as a
// band, and the difference in figures; after each search the panel runs the same search with
// the site's settings and shows both side by side (stats, and how many works changed).
// French only: a tool for the team, not for visitors.
const GlaneDev = (() => {
    const KEY = 'glane.dev';
    // Suggested values ("Revenir aux valeurs proposées"), not the site's: those come from the server.
    const DEFAULTS = { dup_text: 0.92, dup_image: 0.95, div_text: 0.15, div_image: 0.05, max_group: 15, overfetch: 3 };

    const SETTINGS = [
        {
            key: 'dup_text', title: 'Seuil « trop proche » : recherche par mot',
            min: 0.85, max: 0.99, step: 0.005, low: 'regroupe plus', high: 'copies seulement',
            help: `Décide quelles œuvres sont « trop proches » pour apparaître toutes les deux dans la grille
                d'une recherche par mot. Si deux images se ressemblent au-dessus de ce seuil, seule la mieux
                classée reste dans la grille ; l'autre passe dans son onglet « similaires ».
                Plus bas : la grille montre plus de choses différentes. Plus haut : seules les copies sont cachées.
                Repères Mistral : 0,89–0,93 même genre d'objet (deux figurines, deux estampes de geishas) ou
                même objet photographié deux fois (ornement de Noël, 0,926) ; 0,95 même objet, même tirage,
                pages d'un même livre ; 0,97 et plus, copies exactes.`,
        },
        {
            key: 'dup_image', title: 'Seuil « trop proche » : recherche par image',
            min: 0.85, max: 0.99, step: 0.005, low: 'regroupe plus', high: 'copies seulement',
            help: `Même réglage, pour les recherches qui partent d'une image (une œuvre cliquée, une image
                déposée, ou des recommandations). On cherche alors à être plus précis : un seuil plus haut
                laisse voir des œuvres très proches de l'image de départ, tout en cachant leurs doublons
                dans « similaires ». Mêmes repères que ci-dessus.`,
        },
        {
            key: 'div_text', title: 'Variété : recherche par mot',
            min: 0, max: 0.8, step: 0.05, low: 'pertinence pure', high: 'très varié',
            help: `Choisit et ordonne les 200 œuvres de la grille parmi les candidats trouvés. À chaque place,
                Glane prend l'œuvre qui équilibre « proche de la recherche » et « différente de celles déjà
                montrées ». 0 : ordre de pertinence pur, des œuvres qui se ressemblent peuvent se suivre.
                0,3 : formes, couleurs, techniques et contextes variés, le sujet reste respecté. Au-delà de
                0,5 : la grille s'éloigne du sujet (objets hors sujet). L'encoche suit le réglage « Variété »
                du menu, que ce curseur remplace tant que le panneau est actif.`,
        },
        {
            key: 'div_image', title: 'Variété : recherche par image',
            min: 0, max: 0.8, step: 0.05, low: 'pertinence pure', high: 'très varié',
            help: `Même réglage pour les recherches par image. 0 donne les œuvres les plus proches de l'image,
                dans l'ordre ; monter la valeur garde l'exploration ouverte (autres techniques, autres
                contextes) au lieu de montrer, par exemple, toutes les pages du même livre. L'encoche suit le
                réglage « Variété » du menu (les recommandations, elles, utilisent 0,5).`,
        },
        {
            key: 'max_group', title: 'Taille maximale d’un groupe « similaires »',
            min: 2, max: 40, step: 1, low: 'petits groupes', high: 'grands groupes', integer: true,
            help: `Nombre maximum d'œuvres dans l'onglet « similaires » d'une carte. Au-delà, les œuvres en
                trop sortent du groupe et deviennent de nouvelles cartes dans la grille. Les copies exactes
                (au-dessus de 0,97) restent toujours ensemble et ne comptent pas dans cette limite.
                Ne change rien quand les groupes sont petits, ce qui est le cas aux seuils ci-dessus.`,
        },
        {
            key: 'overfetch', title: 'Profondeur de recherche',
            min: 1, max: 6, step: 0.5, low: '200 candidats', high: '1 200 candidats',
            help: `Glane affiche au plus 200 œuvres, mais en cherche 200 × cette valeur dans l'index. Ces
                candidats en plus servent à la variété (plus de choix pour trouver des œuvres différentes)
                et à remplir les « similaires » avec leurs doublons. À 1, la variété n'a plus aucun effet.
                Plus haut : plus de diversité possible, recherche un peu plus lente.`,
        },
    ];

    const load = () => {
        try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch { return null; }
    };
    const saved = load() || {};
    const state = {
        open: Boolean(saved.open),
        active: saved.active !== false,
        values: { ...DEFAULTS, ...(saved.values || {}) },
    };
    const save = () => {
        try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private mode */ }
    };

    // The site's own settings: thresholds, group size and depth from the server (/health),
    // variety from the menu's "Variété" setting, which every search sends.
    let serverBase = { dup_text: 0.92, dup_image: 0.95, max_group: 15, overfetch: 3 };
    // Variety: what the menu's choice gives for this kind of search (app.js, VARIETY).
    const menuVariety = kind => (typeof varietyFor === 'function' ? varietyFor(kind) : 0);
    const baseOf = key => (key.startsWith('div_') ? menuVariety(key === 'div_image' ? 'image' : 'text') : serverBase[key]);

    const num = (s, v) => s.integer ? String(Math.round(v))
        : Number(v).toFixed(s.step < 0.01 ? 3 : 2).replace('.', ',');
    const comma = v => String(v).replace('.', ',');

    let root = null, reportEl = null, rerunTimer = null, reportGen = 0;
    const sliders = new Map();   // key → refresh()

    function rerun() {
        clearTimeout(rerunTimer);
        rerunTimer = setTimeout(() => {
            if (typeof view !== 'undefined' && view === 'results' && typeof runSearch === 'function') runSearch('replace');
        }, 350);
    }
    const refreshAll = () => sliders.forEach(refresh => refresh());

    function build() {
        // Wide screens: the panel takes its own column and the page narrows beside it.
        // Narrower: it floats over the page (bottom sheet on phones) and folds to its title bar.
        const style = document.createElement('style');
        style.textContent = `
            :root { --dev-w: 380px; --dev-accent: #C00000; --dev-thumb: 16px; }
            #dev-panel { position: fixed; top: 0; right: 0; bottom: 0; z-index: 950; width: var(--dev-w);
                display: flex; flex-direction: column; background: var(--panel); color: var(--ink);
                border-left: 1px solid var(--line); font-size: 0.85rem; }
            #dev-panel[hidden] { display: none; }
            #dev-panel .dev-body { overflow-y: auto; padding: 0 20px 40px; flex: 1; overscroll-behavior: contain; }
            #dev-panel h2 { font-family: var(--font-label); font-weight: normal; font-size: 1.1rem; }
            #dev-panel .dev-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 14px 20px 10px; }
            #dev-panel .dev-top-buttons { display: flex; gap: 2px; }
            #dev-panel .dev-top-buttons button { border: 0; background: none; font-size: 1.3rem; line-height: 1; cursor: pointer; width: 32px; height: 32px; }
            #dev-panel .dev-min { display: none; }
            @media (min-width: 980px) {
                html.dev-open .main { margin-right: var(--dev-w); }
                html.dev-open .lightbox { right: var(--dev-w); }
                html.dev-open .fetch-filet { right: var(--dev-w); }
            }
            @media (max-width: 979px) {
                #dev-panel { width: min(var(--dev-w), 100vw); box-shadow: -8px 0 30px rgba(0,0,0,0.12); }
                #dev-panel .dev-min { display: block; }
                #dev-panel.is-min { bottom: auto; }
                #dev-panel.is-min .dev-body { display: none; }
            }
            @media (max-width: 860px) {
                #dev-panel { top: auto; left: 0; width: 100vw; height: 62dvh; border-left: 0;
                    border-top: 1px solid var(--line); box-shadow: 0 -8px 30px rgba(0,0,0,0.12); }
                #dev-panel.is-min { height: auto; }
            }
            #dev-panel details > summary { cursor: pointer; color: var(--muted); list-style: none; font-size: 0.8rem;
                display: inline-flex; gap: 6px; align-items: center; user-select: none; }
            #dev-panel details > summary::-webkit-details-marker { display: none; }
            #dev-panel details > summary::before { content: '+'; display: inline-block; width: 1.2em; height: 1.2em; text-align: center;
                border: 1px solid var(--faint); border-radius: 50%; font-size: 0.72rem; line-height: 1.15em; }
            #dev-panel details[open] > summary::before { content: '–'; }
            #dev-panel details > p { margin-top: 6px; line-height: 1.35; }
            #dev-panel .dev-intro { color: var(--muted); font-style: italic; margin-bottom: 10px; }
            #dev-panel .dev-apply { display: flex; flex-wrap: wrap; gap: 0 8px; align-items: center; margin-bottom: 8px; cursor: pointer; }
            #dev-panel .dev-note { color: var(--muted); font-size: 0.78rem; }
            #dev-panel .dev-apply .dev-note { flex-basis: 100%; padding-left: 21px; }
            #dev-panel .dev-legend { display: flex; gap: 14px; flex-wrap: wrap; color: var(--muted); font-size: 0.76rem; margin: 2px 0 10px; }
            #dev-panel .dev-legend i { display: inline-block; vertical-align: middle; margin-right: 5px; }
            #dev-panel .dev-legend .lg-notch { width: 2px; height: 12px; background: var(--dev-accent); }
            #dev-panel .dev-legend .lg-band { width: 18px; height: 6px; background: var(--dev-accent); opacity: 0.3; }
            #dev-panel .dev-legend .lg-thumb { width: 10px; height: 10px; border-radius: 50%; background: var(--ink); }

            /* Comparison report */
            #dev-panel .dev-report { background: var(--bg); padding: 10px 12px; margin-bottom: 6px;
                font-variant-numeric: lining-nums tabular-nums; line-height: 1.45; }
            #dev-panel .dev-report table { width: 100%; border-collapse: collapse; }
            #dev-panel .dev-report th { font-weight: normal; color: var(--muted); font-size: 0.76rem; text-align: right; padding-bottom: 3px; }
            #dev-panel .dev-report th:first-child, #dev-panel .dev-report td:first-child { text-align: left; }
            #dev-panel .dev-report td { text-align: right; padding: 1px 0 1px 8px; vertical-align: top; }
            #dev-panel .dev-report td.is-diff { color: var(--dev-accent); font-weight: 600; }
            #dev-panel .dev-report .dev-sep td { border-top: 1px solid var(--line); padding-top: 5px; }
            #dev-panel .dev-report .dev-changes { margin-top: 8px; padding-top: 6px; border-top: 1px solid var(--line); }
            #dev-panel .dev-report .dev-bar { display: flex; height: 6px; margin: 3px 0 6px; background: var(--dev-accent); }
            #dev-panel .dev-report .dev-bar span { background: #9A9A9A; }
            #dev-panel .dev-report b { font-weight: 600; }

            /* Sliders: custom track so the notch, the band and the thumb share one geometry */
            #dev-panel .dev-setting { border-top: 1px solid var(--line); padding: 12px 0 8px; }
            #dev-panel .dev-help { color: var(--muted); margin-bottom: 6px; }
            #dev-panel .dev-help p { color: var(--ink); opacity: 0.75; }
            #dev-panel .dev-head { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }
            #dev-panel .dev-head label { font-weight: 600; }
            #dev-panel .dev-value { text-align: right; white-space: nowrap; font-variant-numeric: lining-nums tabular-nums; }
            #dev-panel .dev-value output { font-size: 1rem; }
            #dev-panel .dev-diff { display: block; font-size: 0.74rem; color: var(--muted); }
            #dev-panel .dev-diff.is-diff { color: var(--dev-accent); font-weight: 600; }
            #dev-panel .dev-range { position: relative; height: 34px; margin-top: 2px; }
            #dev-panel .dev-track, #dev-panel .dev-band { position: absolute; top: 11px; height: 4px; border-radius: 2px; }
            #dev-panel .dev-track { left: calc(var(--dev-thumb) / 2); right: calc(var(--dev-thumb) / 2); background: var(--line); }
            #dev-panel .dev-band { background: var(--dev-accent); opacity: 0.3; }
            #dev-panel .dev-notch { position: absolute; top: 4px; width: 2px; height: 18px; margin-left: -1px;
                background: var(--dev-accent); pointer-events: none; }
            #dev-panel .dev-notch span { position: absolute; top: 19px; left: 50%; transform: translateX(-50%);
                font-size: 0.68rem; color: var(--dev-accent); white-space: nowrap; }
            #dev-panel .dev-range input { position: absolute; inset: 0 0 auto 0; width: 100%; height: 26px; margin: 0;
                background: transparent; -webkit-appearance: none; appearance: none; cursor: pointer; }
            #dev-panel .dev-range input::-webkit-slider-runnable-track { height: 26px; background: transparent; }
            #dev-panel .dev-range input::-moz-range-track { height: 26px; background: transparent; }
            #dev-panel .dev-range input::-webkit-slider-thumb { -webkit-appearance: none; width: var(--dev-thumb); height: var(--dev-thumb);
                margin-top: 5px; border-radius: 50%; background: var(--ink); border: 2px solid var(--panel); box-shadow: 0 0 0 1px var(--ink); }
            #dev-panel .dev-range input::-moz-range-thumb { width: var(--dev-thumb); height: var(--dev-thumb); border-radius: 50%;
                background: var(--ink); border: 2px solid var(--panel); box-shadow: 0 0 0 1px var(--ink); }
            #dev-panel .dev-range input:focus-visible { outline: none; }
            #dev-panel .dev-range input:focus-visible::-webkit-slider-thumb { box-shadow: 0 0 0 3px var(--ink); }
            #dev-panel .dev-scale { display: flex; justify-content: space-between; color: var(--muted); font-size: 0.74rem; margin-top: 2px; }
            #dev-panel .dev-actions { display: flex; gap: 8px; margin-top: 16px; flex-wrap: wrap; }
            #dev-panel .dev-actions button { border: 1px solid var(--ink); background: none; padding: 6px 10px; cursor: pointer; }
            #dev-panel .dev-actions button:hover { background: var(--ink); color: var(--panel); }
            #dev-panel.is-off .dev-setting { opacity: 0.45; }
        `;
        document.head.appendChild(style);

        root = document.createElement('aside');
        root.id = 'dev-panel';
        root.setAttribute('aria-label', 'Panneau développeur');
        root.innerHTML = `
            <div class="dev-top"><h2>Panneau développeur</h2>
                <div class="dev-top-buttons">
                    <button type="button" class="dev-min" title="Réduire / déplier" aria-label="Réduire" aria-expanded="true">–</button>
                    <button type="button" class="dev-close" title="Fermer (ou taper /dev)" aria-label="Fermer">×</button>
                </div></div>
            <div class="dev-body">
                <details class="dev-intro"><summary>À propos de ce panneau</summary>
                    <p>Pour ce navigateur seulement : les visiteurs ne voient rien. Chaque changement relance
                    la recherche en cours. Après chaque recherche, le panneau relance la même recherche avec
                    les réglages du site pour comparer. Taper <b>/dev</b> dans la recherche ouvre ou ferme ce
                    panneau ; fermé, le site reprend ses réglages normaux.</p></details>
                <label class="dev-apply"><input type="checkbox" class="dev-active"> Appliquer ces réglages
                    <span class="dev-note">(décocher pour voir le site normal dans la grille)</span></label>
                <div class="dev-report">Lance une recherche pour comparer.</div>
                <div class="dev-legend"><span><i class="lg-notch"></i>réglage du site</span>
                    <span><i class="lg-band"></i>écart</span><span><i class="lg-thumb"></i>réglage en cours</span></div>
            </div>
        `;
        const body = root.querySelector('.dev-body');
        reportEl = root.querySelector('.dev-report');
        const minBtn = root.querySelector('.dev-min');
        minBtn.addEventListener('click', () => {
            const min = root.classList.toggle('is-min');
            minBtn.textContent = min ? '+' : '–';
            minBtn.setAttribute('aria-expanded', String(!min));
        });
        const active = root.querySelector('.dev-active');
        active.checked = state.active;
        active.addEventListener('change', () => {
            state.active = active.checked;
            root.classList.toggle('is-off', !state.active);
            save(); rerun();
        });
        root.classList.toggle('is-off', !state.active);

        for (const s of SETTINGS) {
            const box = document.createElement('div');
            box.className = 'dev-setting';
            const id = `dev-${s.key}`;
            box.innerHTML = `
                <details class="dev-help"><summary>Ce que ça change</summary><p></p></details>
                <div class="dev-head"><label for="${id}"></label>
                    <div class="dev-value"><output for="${id}"></output><span class="dev-diff"></span></div></div>
                <div class="dev-range">
                    <div class="dev-track"></div><div class="dev-band"></div>
                    <div class="dev-notch"><span></span></div>
                    <input type="range" id="${id}" min="${s.min}" max="${s.max}" step="${s.step}">
                </div>
                <div class="dev-scale"><span></span><span></span></div>`;
            box.querySelector('.dev-help p').textContent = s.help.replace(/\s+/g, ' ').trim();
            box.querySelector('label').textContent = s.title;
            const [lo, hi] = box.querySelectorAll('.dev-scale span');
            lo.textContent = s.low;
            hi.textContent = s.high;
            const input = box.querySelector('input');
            const out = box.querySelector('output');
            const diff = box.querySelector('.dev-diff');
            const band = box.querySelector('.dev-band');
            const notch = box.querySelector('.dev-notch');
            // Position on the track, matching the thumb's centre: half a thumb in from each end.
            const at = v => {
                const f = Math.min(1, Math.max(0, (v - s.min) / (s.max - s.min)));
                return `calc(var(--dev-thumb) / 2 + (100% - var(--dev-thumb)) * ${f})`;
            };
            const refresh = () => {
                const v = Number(input.value), b = baseOf(s.key);
                out.textContent = num(s, v);
                notch.style.left = at(b);
                notch.querySelector('span').textContent = `site ${num(s, b)}`;
                const lo2 = Math.min(v, b), hi2 = Math.max(v, b);
                band.style.left = at(lo2);
                band.style.width = `calc(${at(hi2)} - ${at(lo2)})`;
                const d = v - b, same = Math.abs(d) < s.step / 2;
                diff.textContent = same ? '= site' : `${d > 0 ? '+' : '−'}${num(s, Math.abs(d))} vs site`;
                diff.classList.toggle('is-diff', !same);
            };
            input.value = state.values[s.key];
            input.addEventListener('input', refresh);
            input.addEventListener('change', () => {
                state.values[s.key] = Number(input.value);
                save(); rerun();
            });
            sliders.set(s.key, refresh);
            refresh();
            body.appendChild(box);
        }

        const setValues = values => {
            state.values = { ...state.values, ...values };
            for (const s of SETTINGS) root.querySelector(`#dev-${s.key}`).value = state.values[s.key];
            refreshAll(); save(); rerun();
        };
        const actions = document.createElement('div');
        actions.className = 'dev-actions';
        actions.innerHTML = `<button type="button" class="dev-site">Mettre les réglages du site</button>
            <button type="button" class="dev-reset">Valeurs proposées</button>
            <button type="button" class="dev-copy">Copier les valeurs</button>`;
        actions.querySelector('.dev-site').addEventListener('click', () =>
            setValues(Object.fromEntries(SETTINGS.map(s => [s.key, baseOf(s.key)]))));
        actions.querySelector('.dev-reset').addEventListener('click', () => setValues({ ...DEFAULTS }));
        actions.querySelector('.dev-copy').addEventListener('click', async () => {
            const v = state.values;
            const text = [
                'Réglages Glane (panneau /dev)',
                `MISTRAL_DUP_TEXT=${v.dup_text}`,
                `MISTRAL_DUP_IMAGE=${v.dup_image}`,
                `Variété mot=${v.div_text} · image=${v.div_image} · groupe max=${v.max_group} · profondeur=${v.overfetch}`,
            ].join('\n');
            try {
                await navigator.clipboard.writeText(text);
                if (typeof toast === 'function') toast('Valeurs copiées');
            } catch {
                window.prompt('Copier ces valeurs :', text);
            }
        });
        body.appendChild(actions);
        root.querySelector('.dev-close').addEventListener('click', () => toggle(false));
        document.body.appendChild(root);

        // The notches follow the site's settings.
        document.querySelectorAll('input[name="variety"]').forEach(r => r.addEventListener('change', refreshAll));
        fetch('/health').then(r => r.json()).then(h => {
            if (h.tuning_base) { serverBase = { ...serverBase, ...h.tuning_base }; refreshAll(); }
        }).catch(() => { /* keep the built-in values */ });
    }

    // ── Comparison report ──────────────────────────────────────────────────────
    function renderReport(cur, base, changes) {
        reportEl.replaceChildren();
        const table = document.createElement('table');
        const head = table.insertRow();
        const cols = base ? ['', 'Site', 'En cours'] : ['', base === null ? 'Site' : ''];
        for (const c of cols) { const th = document.createElement('th'); th.textContent = c; head.appendChild(th); }
        const rows = [
            ['Recherche', d => (d.mode === 'image' ? 'par image' : 'par mot')],
            ['Seuil « trop proche »', d => comma(d.dup_threshold)],
            ['Variété', d => comma(d.diversity)],
            ['Groupe max · profondeur', d => `${d.max_group} · ${comma(d.overfetch)}`],
            ['Cartes dans la grille', d => d.cards, true],
            ['Cartes avec « similaires »', d => d.groups],
            ['Œuvres regroupées', d => d.hidden],
        ];
        for (const [label, get, sep] of rows) {
            const tr = table.insertRow();
            if (sep) tr.className = 'dev-sep';
            tr.insertCell().textContent = label;
            const shown = base ? [base, cur] : [cur];
            const values = shown.map(get);
            values.forEach(v => {
                const td = tr.insertCell();
                td.textContent = v;
                if (base && String(values[0]) !== String(values[1])) td.classList.toggle('is-diff', td === tr.cells[2]);
            });
        }
        reportEl.appendChild(table);
        if (changes === 'loading') {
            const p = document.createElement('div');
            p.className = 'dev-changes dev-note';
            p.textContent = 'Comparaison avec le site en cours…';
            reportEl.appendChild(p);
        } else if (changes) {
            const box = document.createElement('div');
            box.className = 'dev-changes';
            for (const [label, same, total] of changes) {
                const line = document.createElement('div');
                line.append(`${label} : `);
                const b = document.createElement('b');
                b.textContent = `${total - same} nouvelles`;
                line.append(b, ` sur ${total} (${same} communes avec le site)`);
                const bar = document.createElement('div');
                bar.className = 'dev-bar';
                bar.title = 'gris : communes avec le site · rouge : nouvelles';
                const kept = document.createElement('span');
                kept.style.width = `${total ? (100 * same) / total : 0}%`;
                bar.appendChild(kept);
                box.append(line, bar);
            }
            reportEl.appendChild(box);
        }
    }

    function toggleLayout() {
        // The page narrows or widens with the panel (wide screens): the grid re-fits on 'resize'.
        document.documentElement.classList.toggle('dev-open', state.open);
        requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
    }

    function toggle(open = !state.open) {
        state.open = open;
        save();
        if (open && !root) build();
        if (root) root.hidden = !open;
        toggleLayout();
        if (typeof toast === 'function') toast(open ? 'Panneau développeur ouvert' : 'Panneau développeur fermé : réglages normaux');
    }

    if (state.open) {
        const start = () => { build(); toggleLayout(); };
        if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
        else start();
    }

    return {
        // Overrides to send with a search, or null for the site's normal behaviour.
        tuning: () => (state.open && state.active ? { ...state.values } : null),
        // "/dev" typed as a search: opens or closes the panel. Returns true when it was the command.
        command(text) {
            if (!/^\/dev$/i.test(String(text).trim())) return false;
            toggle();
            return true;
        },
        // After a search's first page: what the server applied (response.debug), compared with
        // the same search run with the site's settings.
        async report(debug, model, request) {
            if (!reportEl || !state.open) return;
            const gen = ++reportGen;
            if (!debug) {
                reportEl.textContent = model === 'clip'
                    ? 'Recherche OpenAI CLIP (relayée à la V2) : ces réglages ne s’y appliquent pas.'
                    : 'Pas d’informations pour cette recherche.';
                return;
            }
            if (!request || !request.tuning) { renderReport(debug, null, null); return; }
            renderReport(debug, undefined, 'loading');
            try {
                const site = { ...request };
                delete site.tuning;
                const all = { offset: 0, page_size: 200 };
                const [mine, theirs] = await Promise.all([
                    postJSON('/search', { ...request, ...all }),
                    postJSON('/search', { ...site, ...all }),
                ]);
                if (gen !== reportGen) return;
                const ids = d => d.results.map(r => r.faiss_id);
                const a = ids(mine), b = ids(theirs);
                const page = request.page_size || 24;
                const common = (x, y) => { const s = new Set(y); return x.filter(i => s.has(i)).length; };
                renderReport(mine.debug, theirs.debug, [
                    ['1re page', common(a.slice(0, page), b.slice(0, page)), Math.min(page, a.length)],
                    ['Toute la grille', common(a, b), a.length],
                ]);
            } catch {
                if (gen === reportGen) renderReport(debug, undefined, null);
            }
        },
    };
})();
