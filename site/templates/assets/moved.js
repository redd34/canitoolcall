// On 404.html: find the same family or model at the engine version the site lists now.
(() => {
  'use strict';
  const el = id => document.getElementById(id);
  const {base, pages} = JSON.parse(el('moved-data').textContent);
  // cells/<engine>/<version>/<family>.html or models/<engine>/<version>/<family>/<model>.html
  const parts = path => /^((?:cells|models)\/[^/]+)\/([^/]+)\/(.+)$/.exec(path) || [];
  const [, kind, version, page] = parts(location.pathname.slice(base.length));
  const current = kind && Object.keys(pages).find(path => {
    const now = parts(path);
    return now[1] === kind && now[3] === page;
  });
  if (!current) return;
  el('old').textContent = version;
  el('current').textContent = pages[current];
  el('current').href = base + current + location.hash;
  el('moved').hidden = false;
})();
