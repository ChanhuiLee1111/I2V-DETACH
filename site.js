(function () {
  if (window.lucide) window.lucide.createIcons();

  // Source-preservation columns of Table 1; the starred rows use purification-aware optimization.
  var results = {
    cog: { name: 'CogVideoX', values: [[97.28,94.83,89.17],[95.97,93.77,86.09],[93.27,89.90,78.42],[94.39,92.52,82.99],[86.39,80.63,65.54],[93.13,92.42,82.34],[83.52,78.30,63.33]] },
    ltx: { name: 'LTX-Video', values: [[97.12,94.22,81.04],[92.63,86.85,69.62],[93.87,90.33,73.24],[94.10,89.67,73.37],[89.85,81.98,60.88],[93.80,89.50,75.12],[88.70,81.08,58.94]] },
    open: { name: 'OpenSora 1.2', values: [[95.73,95.17,87.30],[86.39,88.98,70.08],[84.47,83.39,58.80],[92.20,92.68,77.68],[79.62,73.92,52.10],[91.64,91.97,77.33],[78.95,73.70,51.40]] }
  };
  var tabs = Array.from(document.querySelectorAll('[data-model]'));
  var panel = document.querySelector('#panel-results');
  function selectModel(tab, focus) {
    tabs.forEach(function (item) {
      var selected = item === tab;
      item.setAttribute('aria-selected', String(selected));
      item.tabIndex = selected ? 0 : -1;
    });
    var model = results[tab.dataset.model];
    panel.setAttribute('aria-labelledby', tab.id);
    panel.querySelector('caption').textContent = model.name + ': source-preservation metrics (paper, Table 1)';
    var minima = [0, 1, 2].map(function (column) { return Math.min.apply(null, model.values.map(function (row) { return row[column]; })); });
    panel.querySelectorAll('tbody tr').forEach(function (row, i) {
      row.querySelectorAll('td').forEach(function (cell, j) {
        cell.textContent = '';
        var value = model.values[i][j];
        if (value === minima[j]) {
          var strong = document.createElement('strong');
          strong.textContent = value.toFixed(2);
          cell.appendChild(strong);
        } else cell.textContent = value.toFixed(2);
      });
    });
    if (focus) tab.focus();
  }
  tabs.forEach(function (tab, index) {
    tab.addEventListener('click', function () { selectModel(tab, false); });
    tab.addEventListener('keydown', function (event) {
      var next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next === undefined) return;
      event.preventDefault();
      selectModel(tabs[next], true);
    });
  });

  var dialog = document.querySelector('.figure-dialog');
  if (dialog && typeof dialog.showModal === 'function') {
    document.querySelectorAll('[data-figure]').forEach(function (link) {
      link.addEventListener('click', function (event) {
        event.preventDefault();
        var image = link.querySelector('img');
        dialog.querySelector('img').src = link.href;
        dialog.querySelector('img').alt = image.alt;
        dialog.querySelector('[data-original]').href = link.href;
        dialog.querySelector('.dialog-caption').textContent = link.closest('figure').querySelector('figcaption').textContent;
        dialog.showModal();
      });
    });
    dialog.querySelector('[data-close-figure]').addEventListener('click', function () { dialog.close(); });
    dialog.addEventListener('click', function (event) {
      var bounds = dialog.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
    });
  }

  var copyButton = document.querySelector('[data-copy-bibtex]');
  var bibtex = document.querySelector('#bibtex code');
  var status = document.querySelector('.copy-status');
  if (!copyButton || !bibtex) return;
  copyButton.addEventListener('click', async function () {
    try {
      await navigator.clipboard.writeText(bibtex.textContent);
      status.textContent = 'Copied';
      copyButton.title = 'Copied';
      window.setTimeout(function () { status.textContent = ''; copyButton.title = 'Copy BibTeX'; }, 1800);
    } catch (error) {
      var range = document.createRange();
      range.selectNodeContents(bibtex);
      var selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Copy unavailable; citation selected';
    }
  });
})();
