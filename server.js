require('dotenv').config();

const express      = require('express');
const mongoose     = require('mongoose');
const bcrypt       = require('bcryptjs');
const jwt          = require('jsonwebtoken');
const cookieParser = require('cookie-parser');
const cors         = require('cors');
const path         = require('path');
const { exec }     = require('child_process');
const fs           = require('fs');
const os           = require('os');
const crypto       = require('crypto');

const app = express();

const GOOGLE_CLIENT_ID = process.env.GOOGLE_CLIENT_ID;
const PORT             = process.env.PORT       || 3000;
const MONGO_URI        = process.env.MONGO_URI;
const JWT_SECRET       = process.env.JWT_SECRET;
const GROQ_API_KEY     = process.env.GROQ_API_KEY;

// Python command — use full path for server compatibility
const PY_CMD = process.platform === 'win32' ? 'python' : '/usr/bin/python3';

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(express.json({ limit: '1mb' }));
app.use(express.urlencoded({ extended: true }));
app.use(cookieParser());
app.use(cors());
app.use(express.static(path.join(__dirname, 'public')));

// ── MongoDB ───────────────────────────────────────────────────────────────────
if (!MONGO_URI) {
  console.error('❌ MONGO_URI is not set');
  process.exit(1);
}

mongoose.connect(MONGO_URI)
  .then(async () => {
    console.log('✅ Connected to MongoDB');
    await seedProblems();
  })
  .catch(err => console.error('❌ MongoDB error:', err.message));

// ── Schemas ───────────────────────────────────────────────────────────────────

const userSchema = new mongoose.Schema({
  username:       { type: String, required: true, unique: true, trim: true },
  email:          { type: String, required: true, unique: true, lowercase: true, trim: true },
  password:       { type: String, default: '' },
  googleId:       { type: String, default: '' },
  avatar:         { type: String, default: '' },
  solvedProblems: [{ type: mongoose.Schema.Types.ObjectId, ref: 'Problem' }],
  points:         { type: Number, default: 0 },
  // Profile fields
  fullName:       { type: String, default: '' },
  bio:            { type: String, default: '', maxlength: 300 },
  gender:         { type: String, default: '' },
  birthday:       { type: String, default: '' },
  location:       { type: String, default: '' },
  country:        { type: String, default: '' },
  college:        { type: String, default: '' },
  createdAt:      { type: Date, default: Date.now },
  savedCodes:     { type: Map, of: String, default: {} }
});

const testCaseSchema = new mongoose.Schema({
  input:        String,   // Python-eval-able string e.g. "0" or "[1, 2, 3]"
  displayInput: String,   // optional clean display version shown to user
  expected:     String,   // Python-eval-able expected output
  explanation:  String,   // shown to user for visible tests
  visible:      { type: Boolean, default: false }
}, { _id: false });

const problemSchema = new mongoose.Schema({
  number:       { type: Number, required: true, unique: true },
  title:        { type: String, required: true },
  slug:         { type: String, required: true, unique: true },
  difficulty:   { type: String, enum: ['Easy', 'Medium', 'Hard'], required: true },
  topics:       [String],
  description:  { type: String, required: true },
  starterCode:  { type: String, default: '' },
  functionName: { type: String, required: true },   // e.g. "sigmoid"
  testCases:    [testCaseSchema],                    // all test cases; visible:true = shown on Run
  solvedBy:     { type: Number, default: 0 },
  createdAt:    { type: Date, default: Date.now }
});

const submissionSchema = new mongoose.Schema({
  user:        { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  problem:     { type: mongoose.Schema.Types.ObjectId, ref: 'Problem', required: true },
  code:        { type: String, required: true },
  status:      { type: String, enum: ['Accepted', 'Wrong Answer', 'Error', 'Time Limit Exceeded'], required: true },
  testsPassed: { type: Number, default: 0 },
  testsTotal:  { type: Number, default: 0 },
  runtime:     { type: Number, default: 0 },   // ms
  createdAt:   { type: Date, default: Date.now }
});

const commentSchema = new mongoose.Schema({
  user:     { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  problem:  { type: mongoose.Schema.Types.ObjectId, ref: 'Problem', required: true },
  content:  { type: String, required: true, maxlength: 2000 },
  likes:    { type: Number, default: 0 },
  likedBy:  [{ type: mongoose.Schema.Types.ObjectId, ref: 'User' }],
  createdAt: { type: Date, default: Date.now }
});

const feedbackSchema = new mongoose.Schema({
  name:      { type: String, required: true, trim: true, maxlength: 80 },
  text:      { type: String, required: true, trim: true, maxlength: 2000 },
  createdAt: { type: Date, default: Date.now }
});

const configSchema = new mongoose.Schema({
  key:   { type: String, required: true, unique: true },
  value: { type: mongoose.Schema.Types.Mixed, default: null }
});

const User       = mongoose.model('User',       userSchema);
const Problem    = mongoose.model('Problem',    problemSchema);
const Submission = mongoose.model('Submission', submissionSchema);
const Comment    = mongoose.model('Comment',    commentSchema);
const Feedback   = mongoose.model('Feedback',   feedbackSchema);
const Config     = mongoose.model('Config',     configSchema);

// ── Python Code Runner ───────────────────────────────────────────────────────
// Runs user code via Piston API (no Python runtime needed on server)
// Piston is free, no key required, supports numpy

function buildHarness(userCode, functionName, testCases) {
  const fn       = functionName || 'unknown_function';
  const testsJson = JSON.stringify(
    testCases.map(tc => ({ input: tc.input, expected: tc.expected }))
  );
  return `import sys, json, traceback

try:
    import numpy as np
except ImportError:
    print(json.dumps([{"passed": False, "output": "NumPy not available", "expected": "", "error": True}]))
    sys.exit(0)

# ─── USER CODE ────────────────────────────
${userCode}
# ─────────────────────────────────────────
try:
    _w = gradient_descent(X, y)[0]
except Exception:
    _w = None

def _cmp(actual, expected_str):
    try:
        e = np.array(eval(expected_str), dtype=float)
        a = np.array(actual, dtype=float)
        return bool(np.allclose(a, e, rtol=1e-3, atol=0.5))
    except Exception:
        return str(actual).strip() == expected_str.strip()

_results = []
_tests = ${testsJson}

for _tc in _tests:
    try:
        _inp  = _tc["input"]
        _exp  = _tc["expected"]
        _call = eval(_inp) if "(" in _inp and not _inp.strip().startswith("[") and not _inp.strip().startswith("np.") else eval("${fn}(" + _inp + ")")
        try:
            _arr = np.array(_call, dtype=float)
            _out_str = str(float(_arr)) if _arr.ndim == 0 else json.dumps(_arr.tolist())
        except Exception:
            _out_str = str(_call)
        _passed = _cmp(_call, _exp)
        _results.append({"passed": _passed, "output": _out_str, "expected": _exp})
    except SyntaxError as _e:
        _results.append({"passed": False, "output": f"SyntaxError: {_e.msg} (line {_e.lineno})", "expected": _tc["expected"], "error": True})
        break
    except Exception as _e:
        _tb = traceback.format_exc()
        _last = [l for l in _tb.strip().splitlines() if l.strip()][-1]
        _results.append({"passed": False, "output": _last, "expected": _tc["expected"], "error": True})

print(json.dumps(_results))
`;
}

function runPython(userCode, functionName, testCases, timeoutMs = 10000) {
  return new Promise((resolve) => {
    const id      = crypto.randomBytes(8).toString('hex');
    const tmpFile = path.join(os.tmpdir(), `overfit_${id}.py`);
    const harness = buildHarness(userCode, functionName, testCases);

    try {
      fs.writeFileSync(tmpFile, harness, 'utf8');
    } catch (e) {
      return resolve({ systemError: 'Could not write temp file: ' + e.message });
    }

    const start = Date.now();
    exec(`${PY_CMD} "${tmpFile}"`, { timeout: timeoutMs }, (err, stdout, stderr) => {
      try { fs.unlinkSync(tmpFile); } catch {}
      const runtime = Date.now() - start;

      if (err && err.killed) {
        return resolve({ systemError: 'Time Limit Exceeded', runtime });
      }

      const output = (stdout || '').trim();
      if (!output) {
        const errMsg = (stderr || err?.message || 'Unknown error').trim();
        return resolve({ systemError: errMsg, runtime });
      }

      try {
        const results = JSON.parse(output);
        resolve({ results, runtime });
      } catch {
        resolve({ systemError: stderr || output, runtime });
      }
    });
  });
}

// ── Auth Middleware ───────────────────────────────────────────────────────────

function auth(req, res, next) {
  const token = req.cookies.token || req.headers.authorization?.split(' ')[1];
  if (!token) return res.status(401).json({ error: 'Not authenticated' });
  try {
    req.user = jwt.verify(token, JWT_SECRET);
    next();
  } catch {
    res.status(401).json({ error: 'Invalid token' });
  }
}

function optionalAuth(req, res, next) {
  const token = req.cookies.token || req.headers.authorization?.split(' ')[1];
  if (token) {
    try { req.user = jwt.verify(token, JWT_SECRET); } catch {}
  }
  next();
}

// ── Auth Routes ───────────────────────────────────────────────────────────────

// ── Save / Load user code ─────────────────────────────────────────────────────

app.post('/api/code/save', auth, async (req, res) => {
  try {
    const { slug, code } = req.body;
    if (!slug || code === undefined) return res.status(400).json({ error: 'Missing slug or code' });
    await User.findByIdAndUpdate(req.user.id, { $set: { [`savedCodes.${slug}`]: code } });
    res.json({ success: true });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

app.get('/api/code/load/:slug', auth, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select('savedCodes');
    const code = user?.savedCodes?.get(req.params.slug) || null;
    res.json({ code });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

app.post('/api/auth/register', async (req, res) => {
  try {
    const { username, email, password } = req.body;
    if (!username || !email || !password)
      return res.status(400).json({ error: 'All fields required' });
    if (await User.findOne({ $or: [{ email }, { username }] }))
      return res.status(400).json({ error: 'Username or email already taken' });
    const hashed = await bcrypt.hash(password, 12);
    const user   = await User.create({ username, email, password: hashed });
    const token  = jwt.sign({ id: user._id, username: user.username }, JWT_SECRET, { expiresIn: '7d' });
    res.cookie('token', token, {
      httpOnly: true,
      maxAge: 7 * 24 * 3600 * 1000,
      secure: process.env.NODE_ENV === 'production',
      sameSite: process.env.NODE_ENV === 'production' ? 'none' : 'lax'
    });
    res.json({ success: true, user: { id: user._id, username: user.username } });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/auth/login', async (req, res) => {
  try {
    const { email, password } = req.body;
    const user = await User.findOne({ email });
    if (!user || !await bcrypt.compare(password, user.password))
      return res.status(400).json({ error: 'Invalid credentials' });
    const token = jwt.sign({ id: user._id, username: user.username }, JWT_SECRET, { expiresIn: '7d' });
    res.cookie('token', token, {
      httpOnly: true,
      maxAge: 7 * 24 * 3600 * 1000,
      secure: process.env.NODE_ENV === 'production',
      sameSite: process.env.NODE_ENV === 'production' ? 'none' : 'lax'
    });
    res.json({ success: true, user: { id: user._id, username: user.username, points: user.points } });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/auth/logout', (req, res) => { res.clearCookie('token'); res.json({ success: true }); });

app.get('/api/auth/me', auth, async (req, res) => {
  try {
    const user = await User.findById(req.user.id).select('-password').populate('solvedProblems', 'number title difficulty slug');
    res.json(user);
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Problem Routes ────────────────────────────────────────────────────────────

app.get('/api/problems', optionalAuth, async (req, res) => {
  try {
    const problems = await Problem.find({}, 'number title difficulty topics solvedBy slug').sort({ number: 1 });
    if (req.user) {
      const user = await User.findById(req.user.id).select('solvedProblems points');
      const solvedSet = new Set((user?.solvedProblems || []).map(id => id.toString()));
      return res.json(problems.map(p => ({ ...p.toObject(), solved: solvedSet.has(p._id.toString()) })));
    }
    res.json(problems.map(p => ({ ...p.toObject(), solved: false })));
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.get('/api/problems/:slug', optionalAuth, async (req, res) => {
  try {
    const p = await Problem.findOne({ slug: req.params.slug });
    if (!p) return res.status(404).json({ error: 'Not found' });

    // Return visible test cases to client; hide hidden ones
    const obj = p.toObject();
    obj.visibleTests = obj.testCases.filter(tc => tc.visible).map(tc => ({ ...tc, input: tc.displayInput || tc.input }));
    obj.hiddenCount  = obj.testCases.filter(tc => !tc.visible).length;
    delete obj.testCases; // don't leak all test cases
    res.json(obj);
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Run Code (visible test cases only) ───────────────────────────────────────

app.post('/api/problems/:slug/run', async (req, res) => {
  try {
    const { code } = req.body;
    if (!code) return res.status(400).json({ error: 'No code provided' });

    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Problem not found' });

    const visibleTests = problem.testCases.filter(tc => tc.visible);
    const { results, systemError, runtime } = await runPython(code, problem.functionName, visibleTests);

    if (systemError) {
      return res.json({ success: false, systemError, runtime: runtime || 0 });
    }

    // Annotate with explanation for visible tests
    const annotated = results.map((r, i) => ({
      ...r,
      input:       visibleTests[i]?.displayInput || visibleTests[i]?.input,
      explanation: visibleTests[i]?.explanation || '',
      testNum:     i + 1,
    }));

    res.json({ success: true, results: annotated, runtime });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Submit (all test cases) ───────────────────────────────────────────────────

app.post('/api/problems/:slug/submit', auth, async (req, res) => {
  try {
    const { code } = req.body;
    if (!code) return res.status(400).json({ error: 'No code provided' });

    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Problem not found' });

    const { results, systemError, runtime } = await runPython(code, problem.functionName, problem.testCases, 15000);

    let status, testsPassed, testsTotal;

    if (systemError) {
      status      = systemError === 'Time Limit Exceeded' ? 'Time Limit Exceeded' : 'Error';
      testsPassed = 0;
      testsTotal  = problem.testCases.length;
    } else {
      testsTotal  = results.length;
      testsPassed = results.filter(r => r.passed).length;
      status      = testsPassed === testsTotal ? 'Accepted' : results.some(r => r.error) ? 'Error' : 'Wrong Answer';
    }

    // Save submission
    await Submission.create({
      user: req.user.id, problem: problem._id,
      code, status, testsPassed, testsTotal, runtime: runtime || 0
    });

    // Award points if accepted and not already solved
    if (status === 'Accepted') {
      const user = await User.findById(req.user.id);
      const alreadySolved = user.solvedProblems.some(p => p.toString() === problem._id.toString());
      if (!alreadySolved) {
        const pts = { Easy: 10, Medium: 30, Hard: 50 }[problem.difficulty] || 10;
        await User.findByIdAndUpdate(req.user.id, {
          $addToSet: { solvedProblems: problem._id },
          $inc: { points: pts }
        });
        await Problem.findByIdAndUpdate(problem._id, { $inc: { solvedBy: 1 } });
      }
    }

    // Return results — only show pass/fail for hidden tests, not input/expected
    const safe = systemError ? [] : results.map((r, i) => {
      const tc = problem.testCases[i];
      if (tc.visible) {
        return { ...r, input: tc.input, explanation: tc.explanation, visible: true, testNum: i + 1 };
      } else {
        // Hidden: only reveal pass/fail and output (not expected)
        return { passed: r.passed, output: r.passed ? '' : r.output, visible: false, testNum: i + 1, error: r.error };
      }
    });

    res.json({ status, testsPassed, testsTotal, runtime: runtime || 0, results: safe, systemError });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Submission History ────────────────────────────────────────────────────────

app.get('/api/problems/:slug/submissions', auth, async (req, res) => {
  try {
    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Not found' });
    const subs = await Submission.find({ user: req.user.id, problem: problem._id })
      .sort({ createdAt: -1 }).limit(20).select('-__v');
    res.json(subs);
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Discussion / Comments ─────────────────────────────────────────────────────

app.get('/api/problems/:slug/comments', optionalAuth, async (req, res) => {
  try {
    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Not found' });
    const comments = await Comment.find({ problem: problem._id })
      .sort({ createdAt: -1 }).limit(50)
      .populate('user', 'username');
    const likedByMe = new Set();
    if (req.user) {
      comments.forEach(c => {
        if (c.likedBy.some(id => id.toString() === req.user.id)) likedByMe.add(c._id.toString());
      });
    }
    res.json(comments.map(c => ({
      _id: c._id, content: c.content, likes: c.likes,
      likedByMe: likedByMe.has(c._id.toString()),
      author: c.user.username,
      createdAt: c.createdAt
    })));
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/problems/:slug/comments', auth, async (req, res) => {
  try {
    const { content } = req.body;
    if (!content?.trim()) return res.status(400).json({ error: 'Comment cannot be empty' });
    if (content.length > 2000) return res.status(400).json({ error: 'Comment too long (max 2000 chars)' });
    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Not found' });
    const comment = await Comment.create({ user: req.user.id, problem: problem._id, content: content.trim() });
    await comment.populate('user', 'username');
    res.json({
      _id: comment._id, content: comment.content, likes: 0,
      likedByMe: false, author: comment.user.username, createdAt: comment.createdAt
    });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

app.post('/api/comments/:id/like', auth, async (req, res) => {
  try {
    const comment = await Comment.findById(req.params.id);
    if (!comment) return res.status(404).json({ error: 'Not found' });
    const liked = comment.likedBy.some(id => id.toString() === req.user.id);
    if (liked) {
      await Comment.findByIdAndUpdate(req.params.id, { $pull: { likedBy: req.user.id }, $inc: { likes: -1 } });
      res.json({ liked: false });
    } else {
      await Comment.findByIdAndUpdate(req.params.id, { $addToSet: { likedBy: req.user.id }, $inc: { likes: 1 } });
      res.json({ liked: true });
    }
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── AI Chat (Groq streaming) ──────────────────────────────────────────────────
// Uses Groq free tier: console.groq.com — no credit card, 14,400 req/day
// llama-3.1-8b-instant: ~800 tok/sec, fastest free LLM available
// Streams SSE chunks so text appears word-by-word instantly in the UI

app.post('/api/problems/:slug/chat', auth, async (req, res) => {
  try {
    const { messages, code } = req.body;
    if (!messages || !Array.isArray(messages)) return res.status(400).json({ error: 'messages required' });

    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Not found' });

    // Strip markdown/HTML from description for a cleaner system prompt
    const cleanDesc = problem.description
      .replace(/```[\s\S]*?```/g, '[code block]')
      .replace(/#{1,6}\s/g, '')
      .replace(/<[^>]+>/g, '')
      .replace(/\*\*/g, '')
      .slice(0, 1200);

    const codeSnippet = (code || '').trim().slice(0, 800) || '# (no code written yet)';

    const systemPrompt = `You are OVERFIT AI, an expert ML coding assistant embedded in a coding platform. You help users solve machine learning coding problems in Python using NumPy.

CURRENT PROBLEM:
Title: ${problem.title}
Difficulty: ${problem.difficulty}
Topics: ${problem.topics.join(', ')}
Description: ${cleanDesc}

USER'S CURRENT CODE:
\`\`\`python
${codeSnippet}
\`\`\`

INSTRUCTIONS:
- You have full context of the problem and the user's current code above
- If they have code, analyse it: spot bugs, wrong approach, edge cases, NumPy errors
- Guide with hints first — avoid giving the full solution unless explicitly asked
- Be concise, friendly, and technically precise
- Format code examples with proper markdown code blocks
- Reference specific lines or patterns in their code when relevant
- The platform runs Python 3 with NumPy available`;

    // Set up SSE
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no'); // disable nginx buffering on deployment

    if (!GROQ_API_KEY) {
      // Graceful fallback if no key set
      const fallback = "⚠️ GROQ_API_KEY not configured. Get your free key at **console.groq.com** (no credit card needed) and add it as an environment variable.";
      res.write(`data: ${JSON.stringify({ text: fallback })}\n\n`);
      res.write('data: [DONE]\n\n');
      return res.end();
    }

    const groqRes = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${GROQ_API_KEY}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: 'llama-3.1-8b-instant',
        messages: [
          { role: 'system', content: systemPrompt },
          ...messages.slice(-10) // last 10 turns to stay within context
        ],
        stream: true,
        max_tokens: 1024,
        temperature: 0.55,
      }),
      signal: AbortSignal.timeout(30000)
    });

    if (!groqRes.ok) {
      const err = await groqRes.text();
      res.write(`data: ${JSON.stringify({ error: `Groq API error: ${groqRes.status}` })}\n\n`);
      res.write('data: [DONE]\n\n');
      return res.end();
    }

    // Pipe Groq SSE → client SSE
    const reader = groqRes.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop(); // keep incomplete line

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith('data: ')) continue;
        const payload = trimmed.slice(6);
        if (payload === '[DONE]') { res.write('data: [DONE]\n\n'); continue; }
        try {
          const chunk = JSON.parse(payload);
          const text = chunk.choices?.[0]?.delta?.content;
          if (text) res.write(`data: ${JSON.stringify({ text })}\n\n`);
        } catch {}
      }
    }

    res.write('data: [DONE]\n\n');
    res.end();
  } catch (err) {
    if (!res.headersSent) return res.status(500).json({ error: err.message });
    res.write(`data: ${JSON.stringify({ error: err.message })}\n\n`);
    res.write('data: [DONE]\n\n');
    res.end();
  }
});

// ── Google Sign-In ────────────────────────────────────────────────────────────
// Browser gets a credential token from Google's button → sends it here
// We verify it with one Google API call → find/create user in MongoDB → done
// No redirects, no client secret, no callback URLs needed

app.post('/api/auth/google', async (req, res) => {
  try {
    const { access_token } = req.body;
    if (!access_token) return res.status(400).json({ error: 'No token' });

    // Ask Google who this token belongs to — server-side, secure
    const r = await fetch('https://www.googleapis.com/oauth2/v3/userinfo', {
      headers: { Authorization: `Bearer ${access_token}` }
    });
    if (!r.ok) return res.status(401).json({ error: 'Invalid Google token' });
    const { email, name, picture, sub: googleId } = await r.json();
    if (!email) return res.status(400).json({ error: 'No email from Google' });

    // Find or create user in MongoDB
    let user = await User.findOne({ googleId });
    if (!user) user = await User.findOne({ email });
    if (user) {
      // Always update googleId and avatar (photo may change)
      const updates = {};
      if (!user.googleId) updates.googleId = googleId;
      if (picture && user.avatar !== picture) updates.avatar = picture;
      if (Object.keys(updates).length) await User.findByIdAndUpdate(user._id, { $set: updates });
    } else {
      let base = (name || email.split('@')[0]).toLowerCase().replace(/[^a-z0-9_]/g, '_').slice(0, 18);
      let username = base, n = 1;
      while (await User.findOne({ username })) username = `${base}${n++}`;
      user = await User.create({ username, email, googleId, password: '', avatar: picture || '' });
    }

    const token = jwt.sign({ id: user._id, username: user.username }, JWT_SECRET, { expiresIn: '7d' });
    res.cookie('token', token, {
      httpOnly: true,
      maxAge: 7 * 24 * 3600 * 1000,
      secure: process.env.NODE_ENV === 'production',
      sameSite: process.env.NODE_ENV === 'production' ? 'none' : 'lax'
    });
    res.json({ success: true, user: { id: user._id, username: user.username } });
  } catch (err) {
    console.error('Google sign-in error:', err.message);
    res.status(500).json({ error: 'Google sign-in failed' });
  }
});

// ── Feedback ──────────────────────────────────────────────────────────────────

app.post('/api/feedback', async (req, res) => {
  try {
    const { name, text } = req.body;
    if (!name?.trim() || !text?.trim()) return res.status(400).json({ error: 'Name and text required' });
    await Feedback.create({ name: name.trim(), text: text.trim() });
    res.json({ success: true });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Last Submitted Code (per user per problem) ────────────────────────────────

app.get('/api/problems/:slug/lastcode', auth, async (req, res) => {
  try {
    const problem = await Problem.findOne({ slug: req.params.slug });
    if (!problem) return res.status(404).json({ error: 'Not found' });
    // Return code from most recent submission for this user+problem
    const sub = await Submission.findOne({ user: req.user.id, problem: problem._id })
      .sort({ createdAt: -1 }).select('code status');
    if (!sub) return res.json({ code: null });
    res.json({ code: sub.code, status: sub.status });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Profile & Settings ────────────────────────────────────────────────────────

// Public profile — anyone can view
app.get('/api/profile/:username', optionalAuth, async (req, res) => {
  try {
    const user = await User.findOne({ username: req.params.username })
      .select('-password -googleId -email')
      .populate('solvedProblems', 'difficulty slug title number');
    if (!user) return res.status(404).json({ error: 'User not found' });

    // Rank = position sorted by points
    const rank = await User.countDocuments({ points: { $gt: user.points } }) + 1;

    // Difficulty breakdown
    const easy   = user.solvedProblems.filter(p => p.difficulty === 'Easy').length;
    const medium = user.solvedProblems.filter(p => p.difficulty === 'Medium').length;
    const hard   = user.solvedProblems.filter(p => p.difficulty === 'Hard').length;

    // Total problems per difficulty in DB
    const [totalEasy, totalMedium, totalHard] = await Promise.all([
      Problem.countDocuments({ difficulty: 'Easy' }),
      Problem.countDocuments({ difficulty: 'Medium' }),
      Problem.countDocuments({ difficulty: 'Hard' }),
    ]);

    // Submission heatmap — last 365 days
    const since = new Date(); since.setFullYear(since.getFullYear() - 1);
    const subs = await Submission.find({ user: user._id, createdAt: { $gte: since } })
      .select('createdAt status').sort({ createdAt: 1 });
    const heatmap = {};
    subs.forEach(s => {
      const d = s.createdAt.toISOString().slice(0, 10);
      heatmap[d] = (heatmap[d] || 0) + 1;
    });

    // Recent accepted submissions
    const recent = await Submission.find({ user: user._id, status: 'Accepted' })
      .sort({ createdAt: -1 }).limit(5)
      .populate('problem', 'title slug difficulty number');

    // Stats
    const totalSubs = await Submission.countDocuments({ user: user._id });
    const acceptedSubs = await Submission.countDocuments({ user: user._id, status: 'Accepted' });

    res.json({
      username: user.username,
      avatar: user.avatar,
      fullName: user.fullName,
      bio: user.bio,
      location: user.location,
      country: user.country,
      college: user.college,
      points: user.points,
      rank,
      solved: user.solvedProblems.length,
      easy, medium, hard,
      totalEasy, totalMedium, totalHard,
      heatmap,
      recent: recent.map(s => ({ title: s.problem?.title, slug: s.problem?.slug, difficulty: s.problem?.difficulty, number: s.problem?.number, date: s.createdAt })),
      totalSubs,
      acceptedSubs,
      joinedAt: user.createdAt,
      isOwn: req.user?.id === user._id.toString()
    });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// Update own profile
app.put('/api/profile', auth, async (req, res) => {
  try {
    const allowed = ['fullName', 'bio', 'gender', 'birthday', 'location', 'country', 'college'];
    const updates = {};
    allowed.forEach(f => { if (req.body[f] !== undefined) updates[f] = req.body[f].toString().trim().slice(0, 200); });
    if (updates.bio) updates.bio = updates.bio.slice(0, 300);
    const user = await User.findByIdAndUpdate(req.user.id, { $set: updates }, { new: true }).select('-password');
    res.json({ success: true, user });
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Leaderboard ───────────────────────────────────────────────────────────────

app.get('/api/leaderboard', async (req, res) => {
  try {
    const users = await User.find({}, 'username points solvedProblems').sort({ points: -1 }).limit(20);
    res.json(users.map((u, i) => ({ rank: i + 1, username: u.username, solved: u.solvedProblems.length, points: u.points })));
  } catch (err) { res.status(500).json({ error: err.message }); }
});

// ── Seed Problems ─────────────────────────────────────────────────────────────

async function seedProblems() {
  // ── One-time migration: reset all users for a fresh start ─────────────────
  const RESET_KEY = 'user-reset-v1';
  const migDone = await Config.findOne({ key: RESET_KEY }).catch(() => null);
  if (!migDone) {
    await User.updateMany({}, { $set: { points: 0, solvedProblems: [], savedCodes: {} } });
    await Config.create({ key: RESET_KEY });
    console.log('✅ Migration user-reset-v1: all users reset to fresh start');
  }

  // Always upsert — this ensures existing DB records get new fields like functionName
  await Problem.findOneAndUpdate(
    { slug: 'implement-sigmoid' },
    {
      $set: {
        number: 1,
        title: 'Implement Sigmoid Function',
        slug: 'implement-sigmoid',
        difficulty: 'Easy',
        topics: ['Activation Functions', 'Neural Networks'],
        functionName: 'sigmoid',
        description: `## Implement the Sigmoid Function

The **sigmoid function** is the cornerstone of logistic regression and early neural networks. It "squashes" any real number into the range (0, 1), making it perfect for outputting probabilities.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(x) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">1 + e<sup>−x</sup></span></span></span></span></div>

### Your Task

Implement \`sigmoid(x)\` using NumPy so it works on:
- A single scalar: \`sigmoid(0)\` → \`0.5\`
- A Python list: \`sigmoid([0, 1, -1])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| σ(0) | 0.5 (exactly) |
| σ(+∞) | → 1.0 |
| σ(−∞) | → 0.0 |
| σ(−x) | = 1 − σ(x) |

### Numerical Stability

NumPy's \`exp\` handles large values gracefully — \`np.exp(-1000)\` returns \`0.0\` without overflow, so a straightforward implementation is already stable.

### Why It Matters

In a neural network, the sigmoid is used as an output activation for **binary classification** — the output represents P(class = 1 | input).`,
        starterCode: `import numpy as np

def sigmoid(x):
    """
    Implement the sigmoid activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        Sigmoid of x — same shape as input, values in (0, 1)
    """
    # Your implementation here
    pass
`,
        testCases: [
          { input: '0',          expected: '0.5',                                                    explanation: 'sigmoid(0) should return exactly 0.5 — the midpoint of the function.', visible: true  },
          { input: '1',          expected: '0.7310585786300049',                                     explanation: 'sigmoid(1) ≈ 0.731 — positive inputs map above 0.5.',                  visible: true  },
          { input: '-1',         expected: '0.2689414213699951',                                     visible: false },
          { input: '100',        expected: '1.0',                                                    visible: false },
          { input: '-100',       expected: '0.0',                                                    visible: false },
          { input: '[0, 1, -1]', expected: '[0.5, 0.7310585786300049, 0.2689414213699951]',          visible: false },
          { input: '2',          expected: '0.8807970779778823',                                     visible: false },
        ]
      }
    },
    { upsert: true, new: true }
  );

  // ── Problem 2: Implement ReLU ──────────────────────────────────────────────
  await Problem.findOneAndUpdate(
    { slug: 'implement-relu' },
    {
      $set: {
        number: 2,
        title: 'Implement ReLU Activation',
        slug: 'implement-relu',
        difficulty: 'Easy',
        topics: ['Activation Functions', 'Neural Networks'],
        functionName: 'relu',
        description: `## Implement ReLU Activation

The **Rectified Linear Unit (ReLU)** is the most widely used activation function in modern deep learning. It is a piecewise linear function: it passes positive values through unchanged and clamps everything negative to zero.

### Mathematical Definition

$$f(x) = max(0, x)$$

### Your Task

Implement \`relu(x)\` using NumPy so it works on:
- A single scalar: \`relu(-5)\` → \`0.0\`
- A Python list: \`relu([2, -1, 3])\`
- A NumPy array of any shape

### Key Properties to Verify

| Input | Output |
|---|---|
| x > 0 | x (passes through) |
| x = 0 | 0.0 |
| x < 0 | 0.0 (clamped) |
| f'(x) | 1 if x > 0, else 0 |

### Numerical Stability

ReLU is the most numerically stable activation function — there are no exponentials, no divisions, and no overflow risk. \`np.maximum(0, x)\` handles scalars, lists, and arrays identically.

### Why It Matters

ReLU solved the **vanishing gradient problem** that made sigmoid networks slow to train on deep architectures. Because its gradient is always 1 for positive inputs (never squashed), gradients flow cleanly through many layers — which is why it became the default activation for hidden layers in CNNs, ResNets, and transformers.`,
        starterCode: `import numpy as np

def relu(x):
    """
    Implement the ReLU activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        ReLU of x — same shape as input, all negative values clamped to 0
    """
    # Your implementation here
    pass
`,
        testCases: [
          { input: '-10',         expected: '0.0',                              explanation: 'Negative input — ReLU clamps to zero.',        visible: true  },
          { input: '5',           expected: '5.0',                              explanation: 'Positive input passes through unchanged.',      visible: true  },
          { input: '0',           expected: '0.0',                              visible: false },
          { input: '-1',          expected: '0.0',                              visible: false },
          { input: '3.5',         expected: '3.5',                              visible: false },
          { input: '[2, -1, 3]',  expected: '[2.0, 0.0, 3.0]',                 visible: false },
          { input: '100',         expected: '100.0',                            visible: false },
        ]
      }
    },
    { upsert: true, new: true }
  );

  console.log('✅ Problems synced');

  // ── Problem 3: Softmax ────────────────────────────────────────────────────
  await Problem.findOneAndUpdate(
    { slug: 'implement-softmax' },
    { $set: {
      number: 3,
      title: 'Implement Softmax Function',
      slug: 'implement-softmax',
      difficulty: 'Easy',
      topics: ['Activation Functions', 'Neural Networks'],
      functionName: 'softmax',
      description: `## Implement Softmax Function

The **Softmax function** is used in multi-class classification to convert a vector of K real numbers into a probability distribution. Each element in the output stays in the range (0, 1), and the sum of all elements always equals exactly 1.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(z)<sub>i</sub> = <span class="math-frac"><span class="math-num">e<sup>z<sub>i</sub></sup></span><span class="math-den">Σ<sub>j=1</sub><sup>K</sup> e<sup>z<sub>j</sub></sup></span></span></span></span></div>

### Your Task

Implement \`softmax(z)\` using NumPy so it works on:
- A Python list: \`softmax([1, 2, 3])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| All outputs | In range (0, 1) |
| Sum of outputs | = 1.0 (exactly) |
| softmax([c, c, c]) | = [1/K, 1/K, 1/K] |
| Shift invariance | softmax(z) = softmax(z + c) |

### Numerical Stability

If \`z\` contains large values like 1000, \`np.exp(1000)\` overflows to \`inf\`. The fix: subtract the maximum value before exponentiating — \`np.exp(z - np.max(z))\`. This does not change the output (shift invariance) but prevents overflow entirely.

### Why It Matters

Softmax is the standard output activation for **multi-class classification**. In a neural network like a digit recogniser, the final layer outputs one probability per class — the highest probability is the model's prediction. It's also used inside the **attention mechanism** in transformers.`,
      starterCode: `import numpy as np

def softmax(z):
    """
    Implement the Softmax activation function.

    Args:
        z: list or numpy array of real numbers

    Returns:
        Probability distribution — same shape as input, all values in (0,1), sum = 1
    """
    # Your implementation here
    pass
`,
      testCases: [
        { input: '[1, 2, 3]',       expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', explanation: 'Standard softmax — higher inputs get higher probabilities.', visible: true },
        { input: '[1, 1, 1]',       expected: '[0.3333333333333333, 0.3333333333333333, 0.3333333333333333]',   explanation: 'Equal inputs → uniform distribution.',                  visible: true },
        { input: '[0]',             expected: '[1.0]',                                                           visible: false },
        { input: '[0, 0]',          expected: '[0.5, 0.5]',                                                      visible: false },
        { input: '[-1, 0, 1]',      expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', visible: false },
        { input: '[1000, 1001, 1002]', expected: '[0.09003057317038046, 0.24472847105479767, 0.6652409557748219]', visible: false },
        { input: '[0.5, 0.5]',      expected: '[0.5, 0.5]',                                                      visible: false },
      ]
    }},
    { upsert: true, new: true }
  );

  // ── Problem 4: Tanh ───────────────────────────────────────────────────────
  await Problem.findOneAndUpdate(
    { slug: 'implement-tanh' },
    { $set: {
      number: 4,
      title: 'Implement Tanh Activation',
      slug: 'implement-tanh',
      difficulty: 'Easy',
      topics: ['Activation Functions', 'Neural Networks'],
      functionName: 'tanh',
      description: `## Implement Tanh Activation

The **Hyperbolic Tangent (Tanh)** activation function is similar to Sigmoid but maps input values to a range between **-1 and 1**. Because it is zero-centered, it often helps neural networks converge faster during training compared to the standard Sigmoid.

### Mathematical Definition

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">tanh(x) = <span class="math-frac"><span class="math-num">e<sup>x</sup> − e<sup>−x</sup></span><span class="math-den">e<sup>x</sup> + e<sup>−x</sup></span></span></span></span></div>

### Your Task

Implement \`tanh(x)\` using NumPy so it works on:
- A single scalar: \`tanh(0)\` → \`0.0\`
- A Python list: \`tanh([-1, 1])\`
- A NumPy array of any shape

### Key Properties to Verify

| Property | Value |
|---|---|
| tanh(0) | 0.0 (exactly) |
| tanh(+∞) | → 1.0 |
| tanh(−∞) | → −1.0 |
| tanh(−x) | = −tanh(x) |

### Numerical Stability

NumPy's \`np.exp\` handles extreme values gracefully. For very large positive x, \`e^x\` dominates both numerator and denominator and the result approaches 1.0. For very large negative x, the result approaches −1.0. No special handling required.

### Why It Matters

Tanh was the dominant activation function before ReLU. It is still widely used in **recurrent neural networks (RNNs)** and **LSTMs** because its zero-centered output helps gradients flow in both directions, improving learning in sequence models.`,
      starterCode: `import numpy as np

def tanh(x):
    """
    Implement the Tanh activation function.

    Args:
        x: scalar, list, or numpy array

    Returns:
        Tanh of x — same shape as input, values in (-1, 1)
    """
    # Your implementation here
    pass
`,
      testCases: [
        { input: '0',         expected: '0.0',                  explanation: 'tanh(0) = 0 exactly — the function is zero-centered.', visible: true },
        { input: '100',       expected: '1.0',                  explanation: 'Large positive values saturate at 1.0.',               visible: true },
        { input: '-100',      expected: '-1.0',                 visible: false },
        { input: '1',         expected: '0.7615941559557649',   visible: false },
        { input: '-1',        expected: '-0.7615941559557649',  visible: false },
        { input: '[-1, 0, 1]', expected: '[-0.7615941559557649, 0.0, 0.7615941559557649]', visible: false },
        { input: '0.5',       expected: '0.46211715726000974',  visible: false },
      ]
    }},
    { upsert: true, new: true }
  );

  // ── Problem 5: Leaky ReLU ─────────────────────────────────────────────────
  await Problem.findOneAndUpdate(
    { slug: 'implement-leaky-relu' },
    { $set: {
      number: 5,
      title: 'Implement Leaky ReLU',
      slug: 'implement-leaky-relu',
      difficulty: 'Easy',
      topics: ['Activation Functions', 'Neural Networks'],
      functionName: 'leaky_relu',
      description: `## Implement Leaky ReLU

Standard ReLU suffers from the **"Dying ReLU" problem** — neurons that receive consistently negative inputs output zero forever, their gradients become zero, and they stop learning entirely. **Leaky ReLU** fixes this by allowing a small, non-zero gradient for negative inputs, ensuring every neuron stays active during backpropagation.

### Mathematical Definition

<div class="math-display math-piecewise-box"><span class="math-formula-box"><span class="math-formula-text">f(x, α) = <span class="math-piecewise"><span class="math-case"><span class="math-case-expr">x</span><span class="math-case-cond">if x &gt; 0</span></span><span class="math-case"><span class="math-case-expr">αx</span><span class="math-case-cond">if x ≤ 0</span></span></span></span></span></div>

### Your Task

Implement \`leaky_relu(x, alpha)\` using NumPy so it works on:
- \`x\`: A scalar, list, or NumPy array — the input values
- \`alpha\`: A small positive scalar (the slope for negative values, e.g. \`0.01\`)

### Key Properties to Verify

| Input | Output |
|---|---|
| x > 0 | x (passes through unchanged) |
| x = 0 | 0.0 |
| x < 0 | α × x (small negative, not zero) |

### Numerical Stability

Leaky ReLU is fully stable — it is a simple piecewise linear function with no exponentials or divisions. \`np.where(x > 0, x, alpha * x)\` is the idiomatic NumPy one-liner.

### Why It Matters

Leaky ReLU is a direct upgrade to standard ReLU in architectures where dying neurons are a problem. The slope \`alpha\` is typically set to \`0.01\`. A learnable variant — **Parametric ReLU (PReLU)** — lets the network learn the best \`alpha\` for each neuron automatically.`,
      starterCode: `import numpy as np

def leaky_relu(x, alpha):
    """
    Implement the Leaky ReLU activation function.

    Args:
        x: scalar, list, or numpy array
        alpha: small positive float (slope for negative values, e.g. 0.01)

    Returns:
        Leaky ReLU of x — same shape as input
    """
    # Your implementation here
    pass
`,
      testCases: [
        { input: '-2, 0.01',       expected: '-0.02',           explanation: 'Negative input scaled by alpha instead of clamped to zero.', visible: true },
        { input: '5, 0.01',        expected: '5.0',             explanation: 'Positive input passes through unchanged.',                   visible: true },
        { input: '0, 0.1',         expected: '0.0',             visible: false },
        { input: '-1, 0.1',        expected: '-0.1',            visible: false },
        { input: '3, 0.01',        expected: '3.0',             visible: false },
        { input: '[1, -1], 0.1',   expected: '[1.0, -0.1]',     visible: false },
        { input: '-5, 0.2',        expected: '-1.0',            visible: false },
      ]
    }},
    { upsert: true, new: true }
  );

  // ── Problem 6: Linear Regression ─────────────────────────────────────────
  // deleteOne first so stale testCases arrays are fully replaced on every restart
  await Problem.deleteOne({ slug: 'implement-linear-regression' });
  await Problem.findOneAndUpdate(
    { slug: 'implement-linear-regression' },
    { $set: {
      number: 6,
      title: 'Implement Linear Regression',
      slug: 'implement-linear-regression',
      difficulty: 'Medium',
      topics: ['Regression', 'Gradient Descent', 'Linear Algebra'],
      functionName: 'predict',
      description: `## Implement Linear Regression from Scratch

**Linear regression** is the foundational supervised learning algorithm. Given input-output pairs it finds the straight line (or hyperplane) that minimises the average squared gap between its predictions and the true values.

<br>

You will implement multivariable linear regression's four core functions from scratch using NumPy: a prediction step, an error function (cost), a gradient calculation, and the gradient descent training loop.

<div id="viz-placeholder"></div>

### Prediction Function

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = θ₀x₀ + θ₁x₁ + θ₂x₂ + ··· + θₙxₙ</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item">where <b>x₀ = 1</b> is the bias term. The feature vector therefore becomes: <b>x = [1, x₁, x₂, …, xₙ]</b>. <b>θ₀</b> is the bias weight and <b>θ₁…θₙ</b> are the feature weights.</span>
</div>

In matrix form, with X ∈ ℝ<sup>m×(n+1)</sup> and θ ∈ ℝ<sup>(n+1)×1</sup>:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = θ<sup class="math-transpose">T</sup>x</span></span></div>

### Cost Function

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">J(θ) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">(</span>h<sub>θ</sub>(x<sup>(i)</sup>) − y<sup>(i)</sup><span class="math-paren">)</span><sup class="math-sq">2</sup></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>J(θ)</b> = cost (MSE loss), <b>h<sub>θ</sub>(x<sup>(i)</sup>)</b> = ŷ<sup>(i)</sup> = predicted value, <b>m</b> = number of training samples. This matches <code>np.mean((y − y_pred)²)</code> in your implementation.</span>
</div>

### Gradient of the Loss

To minimise J(θ) we compute how the loss changes w.r.t. every weight. This vector points in the direction of steepest ascent, so we step in the opposite direction:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">∇J = <span class="math-frac"><span class="math-num">−2</span><span class="math-den">m</span></span> X<sup class="math-transpose">T</sup><span class="math-paren">(</span>y − h<sub>θ</sub>(X)<span class="math-paren">)</span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>X<sup>T</sup></b> = transpose of feature matrix, <b>(y − h<sub>θ</sub>(X))</b> = residual vector, <b>m</b> = number of training samples.<br>This returns a <b>vector of length (n+1)</b>, one ∂J/∂θⱼ per weight.</span>
</div>

### Gradient Descent

The update rule for each weight θⱼ, simultaneous update for all j = 0, …, n:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">θⱼ = θⱼ − α · <span class="math-frac"><span class="math-num">∂J</span><span class="math-den">∂θⱼ</span></span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>α</b> = learning rate (step size), the gradient ∂J/∂θⱼ gives the direction of steepest ascent</span>
</div>

**Expanded weight update:**

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">θⱼ = θⱼ − α · <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">(</span>h<sub>θ</sub>(x<sup>(i)</sup>) − y<sup>(i)</sup><span class="math-paren">)</span> · xⱼ<sup>(i)</sup></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>θ₀</b> is the bias (x₀ = 1 always), <b>θ₁…θₙ</b> are the weights for each feature</span>
</div>

### Dataset

The dataset has **5 rows** and **4 features**. A bias column x₀ = 1 is automatically prepended to the feature matrix during training:

<div class="dataset-table-wrap">
<table class="dataset-table">
<thead><tr><th>x₀ (bias)</th><th>x₁</th><th>x₂</th><th>x₃</th><th>x₄</th><th>y (output)</th></tr></thead>
<tbody>
<tr><td>1</td><td>1.0</td><td>2.0</td><td>3.0</td><td>4.0</td><td>14.0</td></tr>
<tr><td>1</td><td>2.0</td><td>3.0</td><td>1.0</td><td>5.0</td><td>18.0</td></tr>
<tr><td>1</td><td>0.5</td><td>1.5</td><td>2.5</td><td>3.5</td><td>10.0</td></tr>
<tr><td>1</td><td>3.0</td><td>1.0</td><td>4.0</td><td>2.0</td><td>15.0</td></tr>
<tr><td>1</td><td>1.5</td><td>2.5</td><td>0.5</td><td>4.5</td><td>13.0</td></tr>
</tbody>
</table>
</div>

The optimal (OLS) weights for this dataset are:

<div class="math-display"><span class="math-formula-box" style="padding:14px 20px;display:inline-block;text-align:left"><table style="font-family:var(--mono);font-size:0.82rem;letter-spacing:0;border-collapse:collapse;border:none"><tr style="border:none"><td style="border:none;padding:0 0 2px 0;white-space:nowrap">w&nbsp;=&nbsp;[</td><td style="border:none;padding:0 6px 2px;text-align:center">11.4667,</td><td style="border:none;padding:0 6px 2px;text-align:center">1.3167,</td><td style="border:none;padding:0 6px 2px;text-align:center">7.9833,</td><td style="border:none;padding:0 6px 2px;text-align:center">1.8333,</td><td style="border:none;padding:0 6px 2px;text-align:center">−2.1333]</td></tr><tr style="border:none"><td style="border:none;padding:0"></td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₀(bias)</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₁</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₂</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₃</td><td style="border:none;padding:0 6px;text-align:center;color:var(--muted2);font-size:0.7rem">w₄</td></tr></table></span></div>

You can verify by hand: for x = [2, 3, 1, 5] with bias prepended → [**1**, 2, 3, 1, 5]:

<div class="math-display"><span class="math-formula-box" style="font-family:var(--mono);font-size:0.78rem;letter-spacing:0;padding:12px 28px;display:block;text-align:left;line-height:2;white-space:nowrap">ŷ = w<sup class="math-transpose">T</sup>x<br>= 11.4667(1) + 1.3167(2) + 7.9833(3) + 1.8333(1) − 2.1333(5) ≈ <b>17.75</b></span></div>

### Your Task

The data is already loaded. Implement the four functions:

- **\`predict(X, w)\`**: Return \`X @ w\`.
- **\`compute_error(y, y_pred)\`**: Return MSE: (1/n) · Σ(yᵢ − ŷᵢ)².
- **\`compute_gradients(X, y, y_pred)\`**: Return (−2/m) · Xᵀ(y − ŷ).
- **\`gradient_descent(X, y, learning_rate, epochs)\`**: Init w to zeros, loop: predict → error → gradients → update. Return **(w, errors)**.


### Why It Matters

Linear regression underpins almost every predictive model in science and engineering. Ridge regression, Lasso, logistic regression, and neural networks all extend its core mechanics. Understanding how the gradient update shrinks the loss teaches the intuition behind backpropagation. Every deep network applies the same chain-rule gradient flow through many stacked layers.

### Key Properties

| Property | Detail |
|---|---|
| Loss surface | Convex bowl. Gradient descent always reaches the global minimum |
| Closed-form solution | w* = (XᵀX)⁻¹Xᵀy (Normal Equation) |
| Why bias column? | Lets the hyperplane shift; without it predictions are forced through origin |
| Learning rate tip | For stable convergence on this dataset, use learning_rate = 0.001 |
| Return of gradient_descent | Tuple (w, errors): weight array and MSE history list |`,
      starterCode: `import numpy as np

# Dataset (do not modify)
X = np.array([
    [1.0, 2.0, 3.0, 4.0],
    [2.0, 3.0, 1.0, 5.0],
    [0.5, 1.5, 2.5, 3.5],
    [3.0, 1.0, 4.0, 2.0],
    [1.5, 2.5, 0.5, 4.5],
])
y = np.array([14.0, 18.0, 10.0, 15.0, 13.0])
# Bias column is added automatically
X = np.c_[np.ones(X.shape[0]), X]

def predict(X, w):
    """
    Compute model predictions.
    Args:
        X : numpy array of shape (n_samples, n_features)
        w : numpy array of shape (n_features,)
    Returns:
        numpy array of predicted values
    """
    pass

def compute_error(y, y_pred):
    """
    Compute the mean squared error between
    true values and predictions.
    Args:
        y      : true target values
        y_pred : predicted values
    Returns:
        float error value
    """
    pass

def compute_gradients(X, y, y_pred):
    """
    Compute the gradient of the loss with respect
    to the model weights.
    Args:
        X      : feature matrix
        y      : true values
        y_pred : predicted values
    Returns:
        gradient vector (same size as weights)
    """
    pass

def gradient_descent(X, y, learning_rate=0.001, epochs=20000):
    """
    Train the model using gradient descent.
    Args:
        X             : feature matrix
        y             : target values
        learning_rate : step size
        epochs        : number of iterations
    Returns:
        w      : learned weight vector
        errors : list of loss values during training
    """
    w = np.zeros(X.shape[1])
    errors = []
    # training loop
    pass
`,
      testCases: [
        {
          input: `np.array([1., 2., 3., 1., 5.]), _w`,
          displayInput: 'np.array([2., 3., 1., 5.])',
          expected: '17.75',
          explanation: '11.4667×1 + 1.3167×2 + 7.9833×3 + 1.8333×1 − 2.1333×5 ≈ 17.75  (x₀=1 is bias)',
          visible: true
        },
        {
          input: `np.array([1., 1.5, 2.5, 0.5, 4.5]), _w`,
          displayInput: 'np.array([1.5, 2.5, 0.5, 4.5])',
          expected: '13.25',
          explanation: '11.4667×1 + 1.3167×1.5 + 7.9833×2.5 + 1.8333×0.5 − 2.1333×4.5 ≈ 13.25  (x₀=1 is bias)',
          visible: true
        },
        { input: 'predict(np.array([1., 0., 0., 0., 0.]), np.array([5., 2., 3., 1., 4.]))',   expected: '5.0',  visible: false },
        { input: 'predict(np.array([1., 1., 1., 1., 1.]), np.array([1., 1., 1., 1., 1.]))',   expected: '5.0',  visible: false },
        { input: 'compute_error(np.array([10., 15.]), np.array([12., 13.]))',                   expected: '4.0',  visible: false },
        { input: 'compute_gradients(np.array([[1.,2.],[1.,3.]]), np.array([4.,6.]), np.array([3.,5.]))', expected: '[-2.0, -5.0]', visible: false },
        { input: 'predict(np.array([[1.,2.,3.,1.,5.],[1.,1.5,2.5,.5,4.5]]), np.array([1.,2.,3.,1.,5.]))', expected: '[40.0, 34.5]', visible: false },
      ]
    }},
    { upsert: true, new: true }
  );

  // ── Problem 7: Logistic Regression ───────────────────────────────────────
  await Problem.findOneAndUpdate(
    { slug: 'implement-logistic-regression' },
    { $set: {
      number: 7,
      title: 'Implement Logistic Regression',
      slug: 'implement-logistic-regression',
      difficulty: 'Medium',
      topics: ['Classification', 'Gradient Descent', 'Logistic Regression'],
      functionName: 'predict',
      description: `## Implement Logistic Regression

Logistic regression is a supervised learning algorithm used for **classification** tasks. In this problem, you will implement binary logistic regression from scratch using gradient descent and NumPy.

In binary logistic regression, the model converts a linear combination of features into a probability using the **sigmoid function**.

---

### Prediction Function

The model computes a linear score and passes it through the sigmoid function:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">h<sub>θ</sub>(x) = σ(w<sup>T</sup>x)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>z = w<sup>T</sup>x</b> is the linear score, <b>σ(z)</b> is the sigmoid activation, <b>w</b> is the weights vector, <b>x</b> is the input features</span>
</div>

<span style="font-weight:700;color:var(--text,#e6edf3)">where σ(z) is defined as:</span>

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">σ(z) = <span class="math-frac"><span class="math-num">1</span><span class="math-den">1 + e<sup>−z</sup></span></span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>z</b> = linear input (w<sup>T</sup>x), <b>e</b> = Euler's number, output is always in (0, 1)</span>
</div>


---

### Log Loss (Binary Cross-Entropy)

Logistic regression is trained by minimizing **log loss**:

<div class="math-display math-wide"><span class="math-formula-box"><span class="math-formula-text">J(w) = −<span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span><span class="math-sum-wrap"><span class="math-sum-sup">m</span><span class="math-sum-sym">Σ</span><span class="math-sum-sub">i=1</span></span><span class="math-paren">[</span>yᵢ log(h<sub>θ</sub>(xᵢ)) + (1 − yᵢ) log(1 − h<sub>θ</sub>(xᵢ))<span class="math-paren">]</span></span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>m</b> = number of training samples, <b>yᵢ</b> = true label (0 or 1), <b>h<sub>θ</sub>(xᵢ)</b> = predicted probability, <b>log</b> = natural logarithm</span>
</div>

> This formula is included for your deeper understanding of how logistic regression learns. \`compute_loss\` is used to monitor training progress. The gradient used for updating weights is derived from this loss function.

---

### Gradient of the Loss

The gradient used for training is:

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">∇J = <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span> X<sup>T</sup>(h<sub>θ</sub>(X) − y)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>X<sup>T</sup></b> = transpose of feature matrix, <b>h<sub>θ</sub>(X) − y</b> = prediction error vector, <b>m</b> = number of samples</span>
</div>

<span style="font-weight:700;color:var(--text,#e6edf3)">Weights are updated using gradient descent:</span>

<div class="math-display"><span class="math-formula-box"><span class="math-formula-text">w = w − α∇J</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item"><b>α</b> = learning rate (step size), <b>∇J</b> = gradient of the loss w.r.t. weights</span>
</div>

**Expanded form:**

<div class="math-display math-wide"><span class="math-formula-box"><span class="math-formula-text">w = w − α · <span class="math-frac"><span class="math-num">1</span><span class="math-den">m</span></span> X<sup>T</sup>(h<sub>θ</sub>(X) − y)</span></span></div>

<div class="math-meta-row">
  <span class="math-meta-item">Subtract a small step in the direction of steepest loss increase, moving the weights towards a lower loss value</span>
</div>

---

### Dataset

This dataset contains **8 samples** with two features (x₁ and x₂). The task is to classify samples into two classes (0 or 1).

<div class="dataset-table-wrap">
<table class="dataset-table">
<thead><tr><th>x₁</th><th>x₂</th><th>y</th></tr></thead>
<tbody>
<tr><td>0.2</td><td>1.1</td><td>0</td></tr>
<tr><td>0.4</td><td>0.9</td><td>0</td></tr>
<tr><td>0.6</td><td>1.3</td><td>0</td></tr>
<tr><td>0.8</td><td>1.2</td><td>0</td></tr>
<tr><td>1.0</td><td>1.8</td><td>1</td></tr>
<tr><td>1.2</td><td>2.0</td><td>1</td></tr>
<tr><td>1.4</td><td>2.2</td><td>1</td></tr>
<tr><td>1.6</td><td>2.3</td><td>1</td></tr>
</tbody>
</table>
</div>

> **Note:** A bias column x₀ = 1 is prepended automatically. You do not need to add it manually; the starter code handles this for you with \`np.c_[np.ones(...), X]\`.

### Your Task

The data is already loaded. Implement the following functions:

- **\`sigmoid(z)\`** → logistic activation function
- **\`compute_loss(y, y_pred)\`** → binary cross-entropy loss
- **\`compute_gradients(X, y, y_pred)\`** → gradient of the loss
- **\`gradient_descent(X, y, learning_rate, epochs)\`** → train weights`,
      starterCode: `import numpy as np
# Dataset (do not modify)
X = np.array([
    [0.2, 1.1],
    [0.4, 0.9],
    [0.6, 1.3],
    [0.8, 1.2],
    [1.0, 1.8],
    [1.2, 2.0],
    [1.4, 2.2],
    [1.6, 2.3],
])
y = np.array([[0],[0],[0],[0],[1],[1],[1],[1]])
# Bias column is already added
X = np.c_[np.ones(X.shape[0]), X]

def sigmoid(z):
    """
    Compute the sigmoid activation.
    Args:
        z : input value
    Returns:
        sigmoid(z)
    """
    pass
def compute_loss(y, y_pred):
    """
    Compute binary cross-entropy (log loss).
    Args:
        y      : true labels
        y_pred : predicted probabilities
    Returns:
        loss value
    """
    pass
def compute_gradients(X, y, y_pred):
    """
    Compute gradient of the loss w.r.t weights.
    Args:
        X      : feature matrix
        y      : true labels
        y_pred : predicted probabilities
    Returns:
        gradient vector
    """
    pass
def gradient_descent(X, y, learning_rate=0.1, epochs=1000):
    """
    Train logistic regression using gradient descent.
    Args:
        X             : feature matrix
        y             : labels
        learning_rate : step size
        epochs        : number of iterations
    Returns:
        w      : learned weight vector
        losses : list of loss values
    """
    w = np.zeros(X.shape[1])
    losses = []
    # training loop
    pass
def predict(X, w):
    X = np.atleast_2d(X)
    X_b = np.c_[np.ones((X.shape[0],1)), X]
    result = (sigmoid(X_b @ w) >= 0.5).astype(int)
    return result.item() if result.size == 1 else result
`,
      testCases: [
        {
          input: `predict(np.array([0.5, 1.0]), _w)`,
          displayInput: 'np.array([0.5, 1.0])',
          expected: '0',
          explanation: 'After training, the learned weights produce z = w₀ + w₁·0.5 + w₂·1.0 ≈ -1.990. Then σ(-1.990) ≈ 0.120, which is below the threshold 0.5, so the predicted class is 0.',
          visible: true
        },
        {
          input: `predict(np.array([1.3, 2.1]), _w)`,
          displayInput: 'np.array([1.3, 2.1])',
          expected: '1',
          explanation: 'After training, the learned weights produce z = w₀ + w₁·1.3 + w₂·2.1 ≈ 2.402. Then σ(2.402) ≈ 0.917, which is above the threshold 0.5, so the predicted class is 1.',
          visible: true
        },
        { input: `predict(np.array([0.2, 1.1]), _w)`, expected: '0', visible: false },
        { input: `predict(np.array([1.6, 2.3]), _w)`, expected: '1', visible: false },
        { input: `predict(np.array([0.3, 1.0]), _w)`, expected: '0', visible: false },
        { input: `predict(np.array([1.4, 2.2]), _w)`, expected: '1', visible: false },
        { input: `sigmoid(0)`, expected: '0.5', visible: false },
      ]
    }},
    { upsert: true, new: true }
  );

}

// ── Page Routes ───────────────────────────────────────────────────────────────

app.get('/leaderboard',       (req, res) => res.sendFile(path.join(__dirname, 'public', 'leaderboard.html')));
app.get('/',                  (req, res) => res.sendFile(path.join(__dirname, 'public', 'index.html')));
app.get('/login',             (req, res) => res.sendFile(path.join(__dirname, 'public', 'login.html')));
app.get('/problems',          (req, res) => res.sendFile(path.join(__dirname, 'public', 'problems.html')));
app.get('/problems/:slug',    (req, res) => res.sendFile(path.join(__dirname, 'public', 'problem.html')));
app.get('/profile/:username', (req, res) => res.sendFile(path.join(__dirname, 'public', 'profile.html')));
app.get('/settings',          (req, res) => res.sendFile(path.join(__dirname, 'public', 'settings.html')));
app.get('/neural',            (req, res) => res.sendFile(path.join(__dirname, 'public', 'neural.html')));

app.listen(PORT, () => console.log(`🚀 OVERFIT running at http://localhost:${PORT}`));
