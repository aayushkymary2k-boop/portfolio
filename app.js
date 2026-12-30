// Resume search: BM25 + fuzzy spelling match, merged with Reciprocal Rank Fusion.
// `also` holds words people search with that the passage itself doesn't use.
const PASSAGES = [
  { src: 'MedGround', id: 'medground', text: 'MedGround is a hybrid RAG assistant that answers medical questions from an 18-textbook corpus.', also: 'project build retrieval augmented generation healthcare best' },
  { src: 'MedGround', id: 'medground', text: 'Implemented the retrieval layer on raw ChromaDB, with BM25, Reciprocal Rank Fusion, batched OpenAI embeddings and cross-encoder reranking using sentence-transformers.', also: 'rag search hybrid python vector database rrf hugging face' },
  { src: 'MedGround', id: 'medground', text: 'Built a LangGraph evaluation pipeline that skips generation and declines when no retrieved passage clears the cross-encoder threshold, so answers stay grounded.', also: 'refuse refusal hallucination grounding routing agent langchain' },
  { src: 'MedGround', id: 'medground', text: 'Curated a 157-question evaluation set across 15 medical topic groups, including deliberately unanswerable questions to measure refusal behavior.', also: 'test testing dataset benchmark decline' },
  { src: 'MedGround', id: 'medground', text: 'Scored faithfulness and context precision with RAGAS.', also: 'evaluation metrics measure quality grounded hallucination accuracy test' },
  { src: 'YouTube transcript chat', id: 'youtube', text: 'Built a RAG system over YouTube video transcripts on LangChain: loaders, splitters, a FAISS vector store and retriever chains.', also: 'project retrieval augmented generation python database prototype' },
  { src: 'YouTube transcript chat', id: 'youtube', text: 'Integrated OpenAI embeddings and refined prompts to reduce hallucination and manage token cost, with a Streamlit interface.', also: 'prompt engineering grounded llm chatbot chat ui cost api rag' },
  { src: 'Research internship', id: 'internship', text: 'Research Intern at the University School of Automation and Robotics, GGSIPU, August to September 2023.', also: 'work job experience internship company employment role' },
  { src: 'Research internship', id: 'internship', text: 'Built a real-time facial recognition system using Python, OpenCV and TensorFlow, with 93% accuracy in testing.', also: 'computer vision face image work deep learning project' },
  { src: 'Research internship', id: 'internship', text: 'Trained on the LFW and MS-Celeb-1M datasets, and worked with a cross-functional team to deploy the system for security and access control.', also: 'teamwork collaborate collaboration production deployment data preprocessing' },
  { src: 'Education', id: 'education', text: 'Bachelor of Technology in Artificial Intelligence and Machine Learning, GGSIPU, Delhi. CGPA 7.8.', also: 'study studied degree college university education btech ai ml gpa grade marks school graduate' },
  { src: 'Education', id: 'education', text: 'Coursework: data structures and algorithms, machine learning, deep learning, NLP, transformers, RAG and TensorFlow.', also: 'courses study subjects dsa natural language processing education ml' },
  { src: 'Skills', id: 'skills', text: 'Languages: Python, C++, Java and SQL.', also: 'programming coding skills code' },
  { src: 'Skills', id: 'skills', text: 'Machine learning: PyTorch, TensorFlow, Hugging Face Transformers, sentence-transformers and OpenCV.', also: 'ml ai skills frameworks libraries stack' },
  { src: 'Skills', id: 'skills', text: 'Retrieval and LLMs: LangChain, LangGraph, RAGAS, ChromaDB, FAISS, BM25 and the OpenAI API.', also: 'skills stack rag generative ai llm' },
  { src: 'Skills', id: 'skills', text: 'Tools: NumPy, Pandas, Streamlit and Git.', also: 'skills stack github data' },
  { src: 'Volunteering', id: 'volunteer', text: 'Volunteered at Anugoonj, GGSIPU’s cultural festival: helped attract close to 300 attendees and collected over ₹20,000 in entry fees.', also: 'leadership responsibility event extracurricular money marketing' },
  { src: 'Contact', id: 'contact', text: 'Email 06719011621.aiml@gmail.com or call +91 87500 53841.', also: 'contact reach hire hiring phone mail number touch available talk recruit github' },
];

const STOP = new Set(('a an and any are as at be been best but by can could did do does for from get give good had has have he her him his how i if in into is it its know long made make me most much my of on or our out she should show so some tell that the their them there they this to use used using was way we were what whats when where which who why will with would you your about aayush kumar').split(' '));
const IRREGULAR = { built: 'build', studied: 'study', studies: 'study', studying: 'study', refusal: 'refus', chroma: 'chromadb' };
const K1 = 1.5, B = 0.75, RRF_K = 60, MIN_COVERAGE = 0.35, FUZZY = 0.6;

const words = s => s.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/['’]/g, '').toLowerCase().match(/[a-z0-9]+(?:\+\+)?/g) || [];
function stem(w) {
  if (IRREGULAR[w]) return IRREGULAR[w];
  if (w.length < 5) return w;
  let s = w.replace(/s$/, '');
  for (const end of ['ation', 'ating', 'ated', 'ate', 'ment', 'ing', 'ed', 'al', 'er', 'e'])
    if (s.endsWith(end) && s.length - end.length >= 4) { s = s.slice(0, -end.length); break; }
  return s;
}
const trigrams = w => { const p = ` ${w} `, g = new Set(); for (let i = 0; i < p.length - 2; i++) g.add(p.slice(i, i + 3)); return g; };
function dice(a, b) { const x = trigrams(a), y = trigrams(b); let n = 0; for (const g of x) if (y.has(g)) n++; return 2 * n / (x.size + y.size); }

const docs = PASSAGES.map(p => words(`${p.text} ${p.src} ${p.also}`).filter(w => !STOP.has(w)).map(stem));
const avg = docs.reduce((n, d) => n + d.length, 0) / docs.length;
const df = new Map();
docs.forEach(d => new Set(d).forEach(t => df.set(t, (df.get(t) || 0) + 1)));
const idf = t => Math.log(1 + (docs.length - (df.get(t) || 0) + 0.5) / ((df.get(t) || 0) + 0.5));

function rank(scores) {
  const order = scores.map((s, i) => [s, i]).filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]);
  return new Map(order.map(([, i], r) => [i, r + 1]));
}

function search(question) {
  const terms = [...new Set(words(question).filter(w => !STOP.has(w)).map(stem))];
  if (!terms.length) return { terms, hits: [] };
  const total = terms.reduce((n, t) => n + idf(t), 0);
  const covered = [], matched = [];

  const bm25 = docs.map(d => terms.reduce((sum, t) => {
    const tf = d.filter(x => x === t).length;
    return sum + idf(t) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * d.length / avg));
  }, 0));
  const fuzzy = docs.map((d, i) => {
    let score = 0; matched[i] = new Set();
    for (const t of terms) {
      let best = 0, word;
      for (const x of d) { const s = x === t ? 1 : t.length > 5 && x.length > 4 ? dice(x, t) : 0; if (s > best) { best = s; word = x; } }
      if (best >= FUZZY) { score += best * idf(t); matched[i].add(word); }
    }
    covered[i] = score / total;
    return score;
  });

  const a = rank(bm25), b = rank(fuzzy);
  const hits = PASSAGES.map((p, i) => ({
    ...p, words: a.get(i), spelling: b.get(i), matched: matched[i], covered: covered[i],
    score: (a.has(i) ? 1 / (RRF_K + a.get(i)) : 0) + (b.has(i) ? 1 / (RRF_K + b.get(i)) : 0),
  })).filter(h => h.score && h.covered >= MIN_COVERAGE).sort((x, y) => y.score - x.score);
  return { terms, hits };
}

const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; };

function highlighted(hit) {
  const p = el('p', 'passage');
  for (const part of hit.text.split(/([A-Za-z0-9]+(?:\+\+)?)/)) {
    const w = words(part)[0];
    p.append(w && !STOP.has(w) && hit.matched.has(stem(w)) ? el('mark', '', part) : part);
  }
  return p;
}

function ask(question) {
  const { terms, hits } = search(question);
  const list = $('#results');
  list.replaceChildren();
  if (!hits.length) {
    $('#status').textContent = terms.length
      ? 'Declined. Nothing in my resume covers that, so I won’t guess.'
      : 'Ask about a project, a skill, or how to reach me.';
    return;
  }
  const top = hits.slice(0, 3);
  $('#status').textContent = `Best ${top.length === 1 ? 'match' : top.length + ' matches'} from ${PASSAGES.length} passages`;
  top.forEach((h, i) => {
    const li = el('li'), body = el('div'), src = el('p', 'src'), link = el('a', '', h.src), ranks = el('div', 'ranks');
    link.href = '#' + h.id;
    src.append(link);
    body.append(highlighted(h), src);
    for (const [name, value] of [['Word rank', h.words ?? 'none'], ['Spelling rank', h.spelling ?? 'none'], ['Fused score', h.score.toFixed(4)]]) {
      const row = el('div'); row.append(el('span', '', name), el('b', '', value)); ranks.append(row);
    }
    li.append(el('span', 'pos', i + 1), body, ranks);
    list.append(li);
  });
}

const input = $('#q');
$('#ask-form').addEventListener('submit', e => { e.preventDefault(); ask(input.value); });
$('.tries').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { input.value = b.textContent; ask(input.value); } });

document.querySelectorAll('#skill-list dd').forEach(dd => {
  dd.replaceChildren(...dd.textContent.split(', ').map(s => { const b = el('button', '', s); b.type = 'button'; return b; }));
});
$('#skill-list').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  input.value = b.textContent; ask(input.value);
  $('#ask-form').scrollIntoView(); input.focus({ preventScroll: true });
});

ask(input.value);

// The resume links appear once resume.pdf has been uploaded next to this file.
fetch('resume.pdf', { method: 'HEAD' }).then(r => {
  if (r.ok) document.querySelectorAll('.resume-link').forEach(n => { n.hidden = false; });
}).catch(() => {});

// Mark the section being read in the side navigation.
const links = [...document.querySelectorAll('.side nav a')];
function spy() {
  const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
  let current = links[0];
  for (const a of links) if (document.querySelector(a.hash).getBoundingClientRect().top < innerHeight * 0.35) current = a;
  if (atEnd) current = links[links.length - 1];
  links.forEach(a => a === current ? a.setAttribute('aria-current', 'true') : a.removeAttribute('aria-current'));
}
addEventListener('scroll', spy, { passive: true });
addEventListener('resize', spy);
spy();
