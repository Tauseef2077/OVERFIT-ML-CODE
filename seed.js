require('dotenv').config();
const mongoose = require('mongoose');
const path     = require('path');
const fs       = require('fs');

// ── Schemas ───────────────────────────────────────────────────────────────────
const testCaseSchema = new mongoose.Schema({
  input:        String,
  displayInput: String,
  expected:     String,
  explanation:  String,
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
  functionName: { type: String, required: true },
  testCases:    [testCaseSchema],
  solvedBy:     { type: Number, default: 0 },
  createdAt:    { type: Date, default: Date.now }
});

const Problem = mongoose.model('Problem', problemSchema);

// ── Main ──────────────────────────────────────────────────────────────────────
async function seed() {
  if (!process.env.MONGO_URI) {
    console.error('❌ MONGO_URI not set in .env');
    process.exit(1);
  }

  await mongoose.connect(process.env.MONGO_URI);
  console.log('✅ Connected to MongoDB\n');

  const problemsDir = path.join(__dirname, 'problems');
  const files = fs.readdirSync(problemsDir)
    .filter(f => f.endsWith('.js'))
    .sort();

  console.log(`Found ${files.length} problem files:\n`);

  for (const file of files) {
    // Clear require cache so re-running seed picks up edits
    const fullPath = path.join(problemsDir, file);
    delete require.cache[require.resolve(fullPath)];
    const data = require(fullPath);

    // Linear regression uses deleteOne to fully replace testCases array
    if (data.slug === 'implement-linear-regression') {
      await Problem.deleteOne({ slug: data.slug });
    }

    await Problem.findOneAndUpdate(
      { slug: data.slug },
      { $set: data },
      { upsert: true, new: true }
    );

    console.log(`  ✅  ${data.number}. ${data.title} (${data.difficulty})`);
  }

  console.log('\n🎉 All problems seeded successfully!\n');
  await mongoose.disconnect();
}

seed().catch(err => {
  console.error('❌ Seed failed:', err.message);
  process.exit(1);
});
