import { getLanguage, t } from './locale.js';

const defaults = { auto_gain_lufs: -18, rider_target_dbfs: -18, rider_range_db: 4 };
const labels = { auto_gain_lufs: 'loudness', rider_target_dbfs: 'riderTarget', rider_range_db: 'riderRange' };

export function gainControls(details) {
  const template = document.getElementById('vocal-processing-template');
  details.append(template.content.cloneNode(true));
  const stages = [...details.querySelectorAll('[data-vocal-gain]')].map(stage => {
    const key = stage.dataset.vocalGain;
    const toggle = stage.querySelector('input');
    const help = stage.querySelector('[data-vocal-help]');
    help.id = `${details.id}-${key}-help`;
    toggle.setAttribute('aria-describedby', help.id);
    return { key, toggle, options: stage.querySelector('.vocal-gain-options'), select: stage.querySelector('select'),
      fields: [...stage.querySelectorAll('[data-vocal-field]')] };
  });
  let enabled = false;
  let busy = false;
  let modes = true;

  function update() {
    details.hidden = !enabled;
    for (const { toggle, options, select, fields } of stages) {
      toggle.disabled = !enabled || busy;
      if (!options) continue;
      options.hidden = !enabled || !toggle.checked;
      select.disabled = options.hidden || busy || !modes;
      const manual = !modes || select.value === 'manual';
      options.querySelector('[data-vocal-mode]').hidden = !modes;
      options.querySelector('[data-vocal-manual]').hidden = !manual;
      options.querySelector('[data-vocal-automatic]').hidden = manual;
      for (const field of fields) field.disabled = options.hidden || !manual || busy;
    }
  }

  details.addEventListener('change', update);
  details.addEventListener('invalid', () => { details.open = true; }, true);
  update();

  return {
    use(options) {
      ({ enabled, busy = false, modes = true } = options);
      update();
    },
    read() {
      const result = {};
      if (!enabled) return result;
      for (const { key, toggle, select, fields } of stages) {
        result[key] = toggle.checked;
        if (!select || !toggle.checked) continue;
        if (modes) result[`${key}_mode`] = select.value;
        for (const field of fields) {
          if (modes && select.value === 'automatic') continue;
          const name = field.dataset.vocalField;
          if (!field.validity.valid || !Number.isFinite(field.valueAsNumber)) {
            details.open = true;
            field.focus();
            const format = new Intl.NumberFormat(getLanguage());
            throw new Error(t('vocalProcessing.invalidLevel', {
              setting: t(`vocalProcessing.${labels[name]}`),
              min: format.format(Number(field.min)), max: format.format(Number(field.max)),
            }));
          }
          result[name] = field.valueAsNumber;
        }
      }
      return result;
    },
    draft() {
      const result = {};
      for (const { key, toggle, select, fields } of stages) {
        result[key] = toggle.checked;
        if (select) result[`${key}_mode`] = select.value;
        for (const field of fields) {
          if (Number.isFinite(field.valueAsNumber) && field.validity.valid) {
            result[field.dataset.vocalField] = field.valueAsNumber;
          }
        }
      }
      return result;
    },
    set(values) {
      details.open = false;
      for (const { key, toggle, select, fields } of stages) {
        toggle.checked = values?.[key] ?? (key === 'dynamics');
        if (select) {
          const manual = key === 'auto_gain' ? values?.auto_gain : Number.isFinite(values?.rider_target_dbfs);
          select.value = values?.[`${key}_mode`] ?? (manual ? 'manual' : 'automatic');
        }
        for (const field of fields) {
          const name = field.dataset.vocalField;
          field.value = values?.[name] ?? defaults[name];
        }
      }
      update();
    },
  };
}
