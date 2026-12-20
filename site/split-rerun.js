import { t } from './locale.js';
import { DEFAULT_RESTORATION, SINGER_ENGINE } from './workflows.js';

export function bindSplitRerun({ getCatalog, renderRestorationChoice, openSetup, request, localizeRequestError, refresh }) {
  const get = id => document.getElementById('split-rerun' + (id ? '-' + id : ''));
  const dialog = get();
  const form = get('form');
  const start = get('step');
  const restore = get('restore');
  const style = get('style');
  const settings = get('settings');
  const error = get('error');
  const setup = get('setup');
  const submit = form.querySelector('[type=submit]');
  const analysis = document.getElementById('singer-analysis').cloneNode(true);
  const getAnalysis = id => analysis.querySelector('#rerun-singer-' + id);
  for (const element of [analysis, ...analysis.querySelectorAll('[id], [aria-describedby]')]) {
    if (element.id) element.id = 'rerun-' + element.id;
    if (element.hasAttribute('aria-describedby')) {
      element.setAttribute('aria-describedby', 'rerun-' + element.getAttribute('aria-describedby'));
    }
  }
  const count = document.getElementById('singer-count').cloneNode(true);
  count.id = 'rerun-singer-count';
  count.removeAttribute('aria-describedby');
  const countLabel = document.createElement('label');
  const countText = document.createElement('span');
  countText.dataset.i18n = 'split.count';
  countLabel.append(countText, count);
  analysis.querySelector('summary').after(countLabel);
  settings.append(analysis);
  let job;
  let busy = false;
  const required = () => [SINGER_ENGINE, ...(start.value === 'restoration' && restore.checked ? [style.value] : [])];

  function update() {
    const catalog = getCatalog();
    const fromRestoration = start.value === 'restoration';
    const choosingRestoration = fromRestoration && restore.checked;
    get('restoration').hidden = !fromRestoration;
    get('style-field').hidden = get('style-help').hidden = !choosingRestoration;
    getAnalysis('clustering-field').hidden = count.value !== '0';
    if (choosingRestoration) renderRestorationChoice(style, get('style-help'), catalog, style.value);
    const prepared = required().every(id => catalog?.engines?.[id]?.ready);
    submit.disabled = busy || !prepared || catalog?.restart_required;
    setup.hidden = !!prepared || busy;
  }

  setup.addEventListener('click', () => openSetup(required()));
  document.getElementById('setup').addEventListener('close', () => {
    if (dialog.open) update();
  });
  form.addEventListener('change', update);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy || submit.disabled) return;
    busy = true;
    error.hidden = true;
    update();
    try {
      await request('/jobs/' + encodeURIComponent(job.id) + '/rerun-split', {
        method: 'POST',
        body: {
          stage: start.value,
          version_name: get('name').value.trim(),
          vocal_restoration: start.value === 'restoration' && restore.checked ? style.value : null,
          singer_split: {
            singers: Number(count.value),
            clustering: getAnalysis('clustering').value,
            step: Number(getAnalysis('step').value),
            smooth: getAnalysis('smooth').checked,
            min_turn: getAnalysis('min-turn').valueAsNumber,
          },
        },
      });
      dialog.close();
      await refresh();
    } catch (problem) {
      error.textContent = localizeRequestError(problem);
      error.hidden = false;
    } finally {
      busy = false;
      update();
    }
  });
  return {
    update() {
      if (dialog.open) update();
    },
    open(selected) {
      if (dialog.open || busy) return;
      job = selected;
      const original = job.singer_split || {};
      countText.textContent = t('split.count');
      count.options[0].textContent = t('split.auto');
      count.value = String(original.singers ?? 0);
      getAnalysis('clustering').value = original.clustering || 'adaptive';
      getAnalysis('step').value = String(original.step ?? 0.1);
      getAnalysis('smooth').checked = original.smooth ?? true;
      getAnalysis('min-turn').value = String(original.min_turn ?? 0.15);
      start.value = 'analysis';
      get('name').value = '';
      restore.checked = job.vocal_stages?.restore ?? true;
      style.value = job.vocal_restoration || DEFAULT_RESTORATION;
      analysis.open = true;
      error.hidden = true;
      update();
      dialog.showModal();
    },
  };
}
