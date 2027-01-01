// Progressive enhancement. Read only the embedded, digest-verified index, including on file://.
(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const data = JSON.parse(el('finder-data').textContent);
  const repos = Object.keys(data);
  const model = el('model');
  const engine = el('engine');
  const scenario = el('scenario');
  const answer = el('answer');
  const published = location.origin === 'https://redd34.github.io'
    && ['/canitoolcall/', '/canitoolcall/index.html'].includes(location.pathname);
  if (published) el('source').textContent = 'Look up all scenarios at the latest published pin';
  const basis = {
    direct: 'Direct evidence',
    shared: 'Shared format only. All scored fixtures use another reference model.',
    mixed: 'Mixed evidence from direct and shared fixtures',
    unscored: 'No scored parser verdict'
  };

  // Words, sizes and whole version numbers: "gemma4" and "gemma-4" are equal, "qwen3.8" and "Qwen3-8B" are not.
  const words = text => ' ' + (text.toLowerCase().match(/\d+(?:\.\d+)*b(?![a-z0-9])|\d+(?:\.\d+)*|[a-z]+/g) || []).join(' ') + ' ';
  const index = repos.map(name => [name, words(name)]);

  // Whole words only. Names with the phrase come before names that have the words apart.
  function named(text) {
    const phrase = words(text);
    if (!phrase.trim()) return [];
    const together = index.filter(([, name]) => name.includes(phrase));
    const found = together.length ? together
      : index.filter(([, name]) => phrase.trim().split(' ').every(word => name.includes(' ' + word + ' ')));
    return found.map(([name]) => name);
  }

  // The last word may be unfinished.
  function typed(query) {
    const phrase = words(query).trimEnd();
    const found = index.filter(([name, text]) => name.toLowerCase().includes(query) || (phrase && text.includes(phrase)));
    return found.length ? found.map(([name]) => name) : named(query);
  }

  // A runtime tag or a converted build names no repository here. Offer originals, as `canitoolcall lookup` does.
  function candidates(query) {
    const build = query.split('/').pop().replace(new RegExp(el('finder').dataset.quant, 'g'), ' ');
    const found = named(build);
    if (found.length) return found;
    // A name with another size is not the original. A name without a size may be.
    const size = /\db /;
    return named(build.split(':')[0]).filter(name => !size.test(words(build)) || !size.test(words(name)));
  }

  function selectScenario(options, selected) {
    // Don't disable or rebuild a focused select as the user moves through it with arrow keys.
    if (scenario.length !== options.length + 1 || options.some((label, i) => scenario.options[i + 1].value !== label)) {
      scenario.replaceChildren(new Option('All scenarios', ''));
      for (const label of options) scenario.add(new Option(label, label));
    }
    scenario.disabled = !options.length;
    scenario.value = selected;
  }

  function show(selected = '') {
    answer.replaceChildren();
    el('actions').hidden = true;
    const query = model.value.trim().toLowerCase().replace(/^https?:\/\/(?:huggingface|hf)\.co\//, '');
    if (!query) return selectScenario([], '');
    let matches = query.includes(':') ? [] : typed(query);
    const guess = !matches.length;
    if (guess) matches = candidates(query);
    const exact = matches.filter(name => name.toLowerCase() === query);
    const repo = exact.find(name => name === model.value) || (exact.length === 1 && exact[0]);
    if (!repo) {
      selectScenario([], '');
      if (!matches.length) {
        answer.textContent = 'No verified model matches. Check the repository ID or browse the family grid.';
        return;
      }
      answer.textContent = guess ? 'This is not a repository in this matrix. Candidates only, not a result for that build. The original may not be listed:'
        : matches.length > 5 ? 'Keep typing or choose a repository.' : 'Choose a repository.';
      for (const name of matches.slice(0, 5)) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = name;
        button.onclick = () => {
          model.value = name;
          change();
          engine.focus();
        };
        answer.append(button);
      }
      return;
    }
    if (!engine.value) {
      selectScenario([], '');
      answer.textContent = 'Choose an engine to see its replay.';
      return;
    }
    const rows = data[repo].filter(row => row.engine + ' ' + row.pin === engine.value);
    if (rows.length !== 1) {
      selectScenario([], '');
      answer.textContent = rows.length ? 'Multiple families match. See the model directory.'
        : 'No verified model replay at this pin. Family results cannot establish model support.';
      return;
    }
    const row = rows[0];
    const labels = Object.keys(row.scenarios).filter(Boolean);
    selectScenario(labels, selected);
    if (selected && scenario.value !== selected) {
      answer.textContent = 'This scenario is unavailable. Choose another scenario or pin.';
      return;
    }

    const result = row.scenarios[selected];
    const title = document.createElement('strong');
    title.textContent = [repo, engine.selectedOptions[0].text, row.date, selected].filter(Boolean).join(' · ');
    const details = document.createElement('p');
    details.textContent = result.withheld
      ? 'No verdict. The disputed results would change the status, so they are left out and none is given.'
      : basis[result.basis];
    for (const [status, count] of Object.entries(result.counts)) {
      const badge = document.createElement('span');
      badge.className = 'badge s-' + status;
      badge.textContent = count + ' ' + status.replace('_', ' ');
      details.append(' ', badge);
    }
    if (result.disputed) {
      const badge = document.createElement('span');
      badge.className = 'badge s-disputed';
      badge.textContent = result.disputed + ' disputed, not counted';
      details.append(' ', badge);
    }
    answer.append(title, details);
    if (result.example) {
      const link = document.createElement('a');
      link.href = row.cell + '#' + result.example.anchor;
      const label = {fail: 'Failing fixture', soft_pass: 'Soft pass', error: 'Harness error', unsupported: 'Unsupported fixture'};
      link.textContent = label[result.example.status] + ' · ' + result.example.id;
      answer.append(link);
    }
    el('actions').hidden = false;
    el('evidence').href = row.page;
    const params = new URLSearchParams({model: repo, engine: engine.value});
    if (selected) params.set('scenario', selected);
    el('share').href = '#' + params;

    // Only offer a command for plain positional arguments from the built index.
    const safe = arg => /^[a-z0-9][a-z0-9._/-]*$/i.test(arg);
    el('cli').hidden = !safe(repo) || !safe(row.engine);
    const lookup = 'canitoolcall lookup ' + repo + ' --engine ' + row.engine;
    el('command').textContent = published ? 'uvx ' + lookup : lookup + ' --matrix ./matrix.json';
    el('copy').textContent = 'Copy command';
  }

  function restore() {
    const params = new URLSearchParams(location.hash.slice(1));
    if (!params.has('model')) return;
    const name = params.get('model');
    const pin = params.get('engine');
    if (!repos.includes(name) || !pin || !Array.from(engine.options).some(o => o.value === pin)) {
      model.value = engine.value = '';
      show();
      answer.textContent = 'This model or pin is unavailable in this build.';
      return;
    }
    model.value = name;
    engine.value = pin;
    show(params.get('scenario') || '');
  }

  // Only write exact catalog selections to history. Keep drafts and unknown names private.
  function change(selected = '') {
    show(selected);
    const hash = el('actions').hidden ? '' : el('share').hash;
    if (hash || new URLSearchParams(location.hash.slice(1)).has('model')) {
      try {
        history.replaceState(null, '', location.pathname + location.search + hash);
      } catch {
        // Browsers may restrict history changes on file://. The selection link still works.
      }
    }
  }
  model.oninput = engine.onchange = () => change();
  scenario.onchange = () => change(scenario.value);
  el('copy').onclick = async () => {
    const command = el('command').textContent;
    try {
      await navigator.clipboard.writeText(command);
      if (command === el('command').textContent) el('copy').textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(el('command'));
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      el('copy').textContent = 'Selected for manual copy';
    }
  };
  window.addEventListener('hashchange', restore);
  el('finder').hidden = false;
  restore();
})();
