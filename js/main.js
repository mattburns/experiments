const list = document.getElementById('list');

// no-store bypasses the browser cache so a new experiment shows up
// immediately, despite GitHub Pages' 10-minute max-age.
fetch('experiments.json', { cache: 'no-store' })
  .then((res) => res.json())
  .then(render)
  .catch(() => {
    list.innerHTML = '<li class="empty">Couldn\'t load experiments.json — try refreshing.</li>';
  });

function render(experiments) {
  if (experiments.length === 0) {
    list.innerHTML = '<li class="empty">Nothing on the bench yet.</li>';
    return;
  }
  experiments.forEach((exp, i) => {
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.className = 'entry';
    link.href = `experiments/${exp.slug}/`;

    const num = document.createElement('span');
    num.className = 'num';
    num.textContent = String(experiments.length - i).padStart(3, '0');

    const icon = document.createElement('span');
    icon.className = 'icon';
    icon.textContent = exp.icon;

    const body = document.createElement('span');
    body.className = 'body';
    const title = document.createElement('h2');
    title.textContent = exp.title;
    const desc = document.createElement('p');
    desc.textContent = exp.description;
    body.append(title, desc);
    if (exp.added) {
      const added = document.createElement('time');
      added.dateTime = exp.added;
      added.textContent = exp.added;
      body.append(added);
    }

    link.append(num, icon, body);
    item.append(link);
    list.append(item);
  });
}
