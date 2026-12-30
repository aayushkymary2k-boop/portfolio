// Show one MedGround pipeline at a time. Without JavaScript all three stay visible.
const tabs = document.querySelector('.arch-tabs');
function showFlow(id) {
  for (const b of tabs.children) {
    const on = b.dataset.flow === id;
    b.setAttribute('aria-pressed', on);
    document.getElementById(b.dataset.flow).hidden = !on;
  }
}
tabs.addEventListener('click', e => { const b = e.target.closest('button'); if (b) showFlow(b.dataset.flow); });
tabs.hidden = false;
showFlow('flow-answer');

// A link straight to #architecture opens it.
if (location.hash === '#architecture') document.querySelector('#architecture').open = true;
