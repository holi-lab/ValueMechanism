(() => {
  const button = document.getElementById('copy-bibtex');
  const code = document.getElementById('bibtex');
  const status = document.getElementById('copy-status');
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent);
      status.textContent = 'Copied.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = 'Select Copy from your browser, or download the BibTeX file.';
    }
  });
})();
