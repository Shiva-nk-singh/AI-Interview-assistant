
const express = require('express');
const cors = require('cors');
const multer = require('multer');
const axios = require('axios');
const dotenv = require('dotenv');
const fs = require('fs');
const natural = require('natural');
const Sentiment = require('sentiment');

dotenv.config();

const app = express();
const PORT = process.env.PORT || 8000;

app.use(cors());
app.use(express.json());

const upload = multer({ storage: multer.memoryStorage() });
const sentimentAnalyzer = new Sentiment();
const tokenizer = new natural.WordTokenizer();

const GROQ_API_KEY = process.env.GROQ_API_KEY;
const GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions";
const MODEL = "llama3-70b-8192";

// === Health check ===
app.get('/', (req, res) => {
  res.send('🎉 AI Interview Backend is running!');
});

// === POST /generate_questions ===
app.post('/generate_questions', upload.single('file'), async (req, res) => {
  try {
    const resumeText = req.file.buffer.toString('utf-8');
    const roundType = req.body.round_type;

    const prompt = `You are an expert interviewer. Based on the resume below, generate 4 ${roundType} interview questions. Number them clearly.\n\nResume:\n${resumeText}\n\n${roundType} Round Questions:\n1.`;

    const payload = {
      model: MODEL,
      messages: [
        { role: "system", content: "You are a helpful interview assistant." },
        { role: "user", content: prompt }
      ]
    };

    const response = await axios.post(GROQ_ENDPOINT, payload, {
      headers: {
        Authorization: `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      }
    });

    const content = response.data?.choices?.[0]?.message?.content;
    res.json({ questions: content });

  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to generate questions." });
  }
});

// === POST /evaluate_answer ===
app.post('/evaluate_answer', async (req, res) => {
  try {
    const { question, candidate_answer } = req.body;

    const feedbackPrompt = `
You are a senior technical interviewer.

Evaluate the candidate’s response to the following interview question and provide detailed, constructive feedback.

Question:
${question}

Answer:
${candidate_answer}

Give your response in the following structured format:

- Score (out of 10):
- Strengths:
- Weaknesses:
- Suggestions for improvement:
`;

    const payload = {
      model: MODEL,
      messages: [
        { role: "system", content: "You are a helpful and experienced interview evaluator." },
        { role: "user", content: feedbackPrompt }
      ]
    };

    const response = await axios.post(GROQ_ENDPOINT, payload, {
      headers: {
        Authorization: `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      }
    });

    const feedback = response.data?.choices?.[0]?.message?.content || 'No feedback generated.';

    // === Evaluate similarity score ===
    const candidateTokens = tokenizer.tokenize(candidate_answer.toLowerCase());
    const questionTokens = tokenizer.tokenize(question.toLowerCase());

    const candidateFreq = new natural.TfIdf();
    candidateFreq.addDocument(candidateTokens.join(' '));
    candidateFreq.addDocument(questionTokens.join(' '));

    const cosineSim = natural.JaroWinklerDistance(candidateTokens.join(' '), questionTokens.join(' '));
    const sentimentResult = sentimentAnalyzer.analyze(candidate_answer);

    res.json({
      feedback,
      scores: {
        keyword_score: Math.round(cosineSim * 100),
        sentiment_score: sentimentResult.comparative.toFixed(2)
      }
    });

  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to evaluate answer." });
  }
});

// === POST /generate_feedback ===
app.post('/generate_feedback', async (req, res) => {
  try {
    const { question, candidate_answer } = req.body;

    const prompt = `
You are a senior technical interviewer.

Evaluate the candidate’s response to the following interview question.

Question:
${question}

Answer:
${candidate_answer}

Give your feedback in the following format:

**Score (out of 10):**
...

**Strengths:**
...

**Areas to Improve:**
...

**Suggestions for Improvement:**
...`;

    const payload = {
      model: MODEL,
      messages: [
        { role: "system", content: "You are a helpful and detail-oriented interview coach." },
        { role: "user", content: prompt }
      ]
    };

    const response = await axios.post(GROQ_ENDPOINT, payload, {
      headers: {
        Authorization: `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      }
    });

    const content = response.data?.choices?.[0]?.message?.content;
    res.json({ feedback: content });

  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to generate feedback." });
  }
});

app.listen(PORT, () => {
  console.log(`🚀 Server is running at http://localhost:${PORT}`);
});
