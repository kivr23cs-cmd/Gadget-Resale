const express = require('express');
const axios = require('axios');
const path = require('path');
const session = require('express-session');
const mongoose = require('mongoose');

const app = express();
const PYTHON_API = 'http://localhost:5000/api';
const MONGO_URI = 'mongodb://localhost:27017/gadget_resale';

mongoose.connect(MONGO_URI)
  .then(() => console.log('MongoDB connected'))
  .catch(() => console.log('MongoDB unavailable – running without DB'));

app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));
app.use(express.static(path.join(__dirname, 'public')));
app.use(express.urlencoded({ extended: true }));
app.use(express.json());

app.use(session({
  secret: 'gadget_resale_secret_2024',
  resave: false,
  saveUninitialized: false,
  cookie: { maxAge: 7 * 24 * 60 * 60 * 1000 }
}));

app.use((req, res, next) => {
  res.locals.user = req.session?.userId
    ? { id: req.session.userId, name: req.session.userName }
    : null;
  next();
});

// ── No-cache headers on all protected responses ──────────────────────────
const noCache = (req, res, next) => {
  res.set({
    'Cache-Control': 'no-store, no-cache, must-revalidate, private',
    'Pragma':        'no-cache',
    'Expires':       '0'
  });
  next();
};

const requireAuth = (req, res, next) => {
  if (!req.session?.userId) {
    // For AJAX auth-check requests return JSON, otherwise redirect
    if (req.headers['x-auth-check']) return res.status(401).json({ auth: false });
    return res.redirect('/login');
  }
  next();
};

const VALID_CATEGORIES = ['mobile', 'laptop', 'tablet', 'smartwatch', 'desktop', 'camera'];

// ── Public routes ──────────────────────────────────────────────────────────
app.get('/', (req, res) => {
  res.redirect(req.session?.userId ? '/home' : '/login');
});

app.get('/login', (req, res) => {
  if (req.session?.userId) return res.redirect('/home');
  res.render('login', { error: null });
});

app.post('/login', async (req, res) => {
  const { email, password } = req.body;
  if (!email || !password)
    return res.render('login', { error: 'Email and password are required.' });
  try {
    const User = require('./models/User');
    const user = await User.findOne({ email });
    if (!user || !(await user.comparePassword(password)))
      return res.render('login', { error: 'Invalid email or password.' });
    req.session.userId = user._id;
    req.session.userName = user.name;
    res.redirect('/home');
  } catch {
    res.render('login', { error: 'Something went wrong. Try again.' });
  }
});

app.get('/signup', (req, res) => {
  if (req.session?.userId) return res.redirect('/home');
  res.render('signup', { error: null, values: {} });
});

app.post('/signup', async (req, res) => {
  const { name, email, password, confirm_password } = req.body;
  const values = { name, email };
  if (!name || !email || !password)
    return res.render('signup', { error: 'All fields are required.', values });
  if (password !== confirm_password)
    return res.render('signup', { error: 'Passwords do not match.', values });
  if (password.length < 6)
    return res.render('signup', { error: 'Password must be at least 6 characters.', values });
  try {
    const User = require('./models/User');
    const exists = await User.findOne({ email });
    if (exists)
      return res.render('signup', { error: 'Email already registered. Please login.', values });
    const user = await User.create({ name, email, password });
    req.session.userId = user._id;
    req.session.userName = user.name;
    res.redirect('/home');
  } catch {
    res.render('signup', { error: 'Something went wrong. Try again.', values });
  }
});

// ── Auth check endpoint (called by client-side guard) ─────────────────────
app.get('/api/auth-check', (req, res) => {
  res.set('Cache-Control', 'no-store');
  if (req.session?.userId) return res.json({ auth: true });
  res.status(401).json({ auth: false });
});

// ── Logout — destroy session + clear cookie ────────────────────────────────
app.get('/logout', (req, res) => {
  req.session.destroy(() => {
    res.clearCookie('connect.sid');
    res.set('Cache-Control', 'no-store, no-cache, must-revalidate, private');
    res.redirect('/login');
  });
});

// ── Protected routes ───────────────────────────────────────────────────────

app.get('/home', requireAuth, noCache, (req, res) => res.render('index'));

app.get('/gadget/:category', requireAuth, noCache, (req, res) => {
  const category = req.params.category.toLowerCase();
  if (!VALID_CATEGORIES.includes(category)) return res.redirect('/home');
  res.render('gadget', { category });
});

app.post('/predict', requireAuth, noCache, async (req, res) => {
  try {
    const { data } = await axios.post(`${PYTHON_API}/predict`, req.body);
    try {
      const User = require('./models/User');
      await User.findByIdAndUpdate(req.session.userId, {
        $push: { predictions: { $each: [{ ...req.body, predicted_price: data.predicted_price }], $slice: -50 } }
      });
    } catch (_) {}
    res.render('result', { input: req.body, result: data });
  } catch (err) {
    res.render('error', { message: err.response?.data?.error || err.message });
  }
});

app.get('/history', requireAuth, noCache, async (req, res) => {
  try {
    const User = require('./models/User');
    const user = await User.findById(req.session.userId).lean();
    const records = (user?.predictions || []).reverse();
    res.render('history', { records });
  } catch {
    res.render('history', { records: [] });
  }
});

app.get('/profile', requireAuth, noCache, async (req, res) => {
  try {
    const User = require('./models/User');
    const user = await User.findById(req.session.userId).lean();
    const predictions = (user?.predictions || []).reverse().slice(0, 20);
    res.render('profile', { user, predictions });
  } catch {
    res.redirect('/home');
  }
});

app.get('/about', requireAuth, noCache, (req, res) => res.redirect('/home'));

app.listen(3000, () => console.log('Frontend running at http://localhost:3000'));
