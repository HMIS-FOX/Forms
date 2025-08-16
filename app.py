import sys
import types
import traceback
import re
import os
import uuid
import wave
import json
import openai
import oracledb
import stripe
import sqlite3
import logging

#for medical or not
import threading

_zero_shot_classifier = None
_model_lock = threading.Lock()

from werkzeug.security import generate_password_hash, check_password_hash

import smtplib
import secrets
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta

from flask import g, Flask, request, jsonify, send_from_directory, render_template, redirect, session, url_for, flash, current_app, abort
from werkzeug.utils import secure_filename

from celery import Celery
from celery.result import AsyncResult

from flask_cors import CORS
from dotenv import load_dotenv
from waitress import serve
from pathlib import Path

# Stub audioop/pyaudioop for pydub
_audioop = types.ModuleType("audioop")
_audioop.ratecv = lambda data, width, channels, inrate, outrate, state: (data, state)
sys.modules["audioop"] = _audioop
sys.modules["pyaudioop"] = _audioop

from pydub import AudioSegment
from vosk import Model, KaldiRecognizer
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv("app.env")

# Flask
app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'a_fallback_secret_key_for_development_only')

max_upload_mb = int(os.getenv('MAX_UPLOAD_SIZE_MB', 25))
app.config['MAX_CONTENT_LENGTH'] = max_upload_mb * 1024 * 1024

CORS(app, resources={r"/api/*": {"origins": ["https://diagnovoice.app"]}})

UPLOAD_DIR = './uploads'
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR

# Celery
app.config['broker_url'] = os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/0')
app.config['result_backend'] = os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/1')

# from transformers import pipeline  -- lazy import inside loader

def load_zero_shot_model():
	global _zero_shot_classifier
	with _model_lock:
		if _zero_shot_classifier is None:
			try:
				from transformers import pipeline
				_zero_shot_classifier = pipeline(
					"zero-shot-classification",
					model="MoritzLaurer/mini-xlm-r-distill"
				)
			except Exception as e:
				logger.warning(f"Zero-shot model unavailable: {e}")
				_zero_shot_classifier = False  # sentinel
	return _zero_shot_classifier

def is_non_medical(text):
	classifier = load_zero_shot_model()
	if classifier is False:
		# Model not available; treat as medical to avoid blocking legit content
		return False
	result = classifier(
		text,
		candidate_labels=["medical", "non-medical"],
		hypothesis_template="This text is about {}."
	)
	top_label = result['labels'][0]
	return top_label != "medical"

celery_app = Celery(app.name, broker=app.config['broker_url'], backend=app.config['result_backend'])
celery_app.conf.update(app.config)
celery_app.conf.broker_transport_options = {
	'retry_policy': {
		'max_retries': 3,
		'interval_start': 0,
		'interval_step': 0.2,
		'interval_max': 0.5
	}
}
celery_app.conf.worker_cancel_long_running_tasks_on_connection_loss = True

# OpenAI
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# Oracle env (optional)
LOCAL_USER  = os.getenv('LOCAL_ORACLE_USER')
LOCAL_PASS  = os.getenv('LOCAL_ORACLE_PASS')
LOCAL_DSN   = os.getenv('LOCAL_ORACLE_DSN')
REMOTE_USER = os.getenv('REMOTE_ORACLE_USER')
REMOTE_PASS = os.getenv('REMOTE_ORACLE_PASS')
REMOTE_DSN  = os.getenv('REMOTE_ORACLE_DSN')

if not all([LOCAL_USER, LOCAL_PASS, LOCAL_DSN, REMOTE_USER, REMOTE_PASS, REMOTE_DSN]):
	logger.warning("Some Oracle DB env vars are not set. Oracle DB functions might fail.")

# Stripe
STRIPE_PUBLIC_KEY = os.getenv("STRIPE_PUBLIC_KEY", "pk_test_123")
STRIPE_SECRET_KEY = os.getenv("STRIPE_SECRET_KEY", "sk_test_123")
stripe.api_key = STRIPE_SECRET_KEY

# Email
SMTP_SERVER = os.getenv('SMTP_SERVER', 'mail.privateemail.com')
SMTP_PORT = int(os.getenv('SMTP_PORT', 587))
SMTP_USERNAME = os.getenv('SMTP_USERNAME', '')
SMTP_PASSWORD = os.getenv('SMTP_PASSWORD', '')
FROM_EMAIL = os.getenv('FROM_EMAIL', SMTP_USERNAME)
FROM_NAME = os.getenv('FROM_NAME', 'DiagnoVoice')
SITE_URL = os.getenv('SITE_URL', 'https://diagnovoice.app')

# SQLite
DATABASE = 'diagnovoice_users.db'

def get_db():
	if 'db' not in g:
		db_path = current_app.config.get('DATABASE', os.path.join(current_app.root_path, 'diagnovoice_users.db'))
		g.db = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False)
		g.db.row_factory = sqlite3.Row
		g.db.execute('PRAGMA foreign_keys = ON')
	return g.db

def get_db_connection_for_celery():
	conn = sqlite3.connect(DATABASE)
	conn.row_factory = sqlite3.Row
	conn.execute('PRAGMA foreign_keys = ON')
	return conn

def init_db():
	with sqlite3.connect(DATABASE) as conn:
		cursor = conn.cursor()
		cursor.execute('''
			CREATE TABLE IF NOT EXISTS users (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				email TEXT UNIQUE NOT NULL,
				password TEXT NOT NULL,
				is_paid INTEGER DEFAULT 0,
				usage_count INTEGER DEFAULT 0,
				is_verified INTEGER DEFAULT 0,
				verification_token TEXT,
				token_expires TEXT
			)
		''')
		cursor.execute('''
			CREATE TABLE IF NOT EXISTS un_wanted (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				bad_text TEXT NOT NULL,
				timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
			)
		''')
		cursor.execute('''
			CREATE TABLE IF NOT EXISTS transcripts (
				rec_id TEXT PRIMARY KEY,
				text TEXT,
				summary TEXT,
				timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
			)
		''')
		conn.commit()

@app.teardown_appcontext
def close_connection(exception):
	db = g.pop('db', None)
	if db is not None:
		db.close()

# Helpers
def is_valid_email(email):
	return re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email) is not None

from pathlib import Path as _Path

def load_service_codes(path):
	codes = {}
	if not _Path(path).exists():
		logger.warning(f"Warning: Service codes file not found at {path}")
		return codes
	with open(path, encoding='utf-8') as f:
		for line in f:
			if ':' in line:
				code, name = line.strip().split(':', 1)
				codes[name.strip()] = code.strip()
	return codes

SERVICE_CODES = load_service_codes('services.txt')

def load_medications(path):
	meds = set()
	if not _Path(path).exists():
		logger.warning(f"Warning: Medications file not found at {path}")
		return meds
	with open(path, encoding='utf-8') as f:
		for line in f:
			n = line.strip()
			if n:
				meds.add(n)
	return meds

MEDICATIONS = load_medications('medications.txt')

def inject_codes(text):
	for name, code in SERVICE_CODES.items():
		esc = re.escape(name)
		pattern = rf'(?i)\b{esc}\b'
		text = re.sub(pattern, lambda m, code=code: f"{m.group(0)} (Code: {code})", text)
	return text

_CLEAN_TEXT_PATTERN = re.compile(r'[^\w\s.,!?-]')

def clean_text(text):
	if text is None:
		return ''
	text = str(text)
	return _CLEAN_TEXT_PATTERN.sub('', text).strip()

_UNWANTED_PATTERN = None

def _get_unwanted_phrases():
	global _UNWANTED_PATTERN
	if _UNWANTED_PATTERN is None:
		try:
			conn = get_db_connection_for_celery()
			cursor = conn.cursor()
			cursor.execute("SELECT bad_text FROM un_wanted")
			phrases = [row['bad_text'] for row in cursor.fetchall()]
			cursor.close()
			conn.close()
			if phrases:
				escaped = [re.escape(p) for p in phrases]
				_UNWANTED_PATTERN = re.compile(r'(' + '|'.join(escaped) + r')', re.IGNORECASE)
			else:
				_UNWANTED_PATTERN = re.compile(r'(?!x)x')
		except Exception as e:
			logger.error(f"Failed to load unwanted phrases: {e}")
			_UNWANTED_PATTERN = re.compile(r'(?!x)x')
	return _UNWANTED_PATTERN

def clean_transcript(text):
	if text is None:
		return ''
	text = clean_text(text)
	if not text:
		return ''
	pattern = _get_unwanted_phrases()
	cleaned = pattern.sub('', text)
	return cleaned.strip()

# Vosk model path (Linux-friendly default, override via env VOSK_MODEL_PATH)
VOSK_MODEL_PATH = Path(os.getenv('VOSK_MODEL_PATH', '/models/vosk-model-ar-mgb2-0.4'))

def vosk_stt(input_path: str) -> str:
	if not VOSK_MODEL_PATH.exists():
		raise FileNotFoundError(f"Vosk model not found at {VOSK_MODEL_PATH}")
	wav_path = str(Path(input_path).with_suffix('.wav'))
	AudioSegment.from_file(input_path).set_frame_rate(16000).set_channels(1).export(wav_path, format='wav')
	wf = wave.open(wav_path, "rb")
	model = Model(str(VOSK_MODEL_PATH))
	rec = KaldiRecognizer(model, wf.getframerate())
	transcript = ""
	while True:
		data = wf.readframes(4000)
		if len(data) == 0:
			break
		if rec.AcceptWaveform(data):
			res = json.loads(rec.Result())
			transcript += res.get("text", "") + " "
	final = json.loads(rec.FinalResult()).get("text", "")
	return (transcript + final).strip()

def google_stt(path: str) -> str:
	return ""

PROMPTS_DIR = Path(__file__).parent / "prompts"
if not (PROMPTS_DIR / "summary_prompt.txt").exists():
	raise FileNotFoundError(f"Prompt file not found: {PROMPTS_DIR / 'summary_prompt.txt'}")
if not (PROMPTS_DIR / "diagnosis_prompt.txt").exists():
	raise FileNotFoundError(f"Prompt file not found: {PROMPTS_DIR / 'diagnosis_prompt.txt'}")

SUMMARY_TMPL = (PROMPTS_DIR / "summary_prompt.txt").read_text(encoding="utf-8")
DIAGNOSIS_TMPL = (PROMPTS_DIR / "diagnosis_prompt.txt").read_text(encoding="utf-8")

def insert_db(user, pwd, dsn, table, cols, vals):
	try:
		conn = oracledb.connect(user=user, password=pwd, dsn=dsn)
		cur = conn.cursor()
		sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join(f':{i+1}' for i in range(len(vals)))})"
		cur.execute(sql, vals)
		conn.commit()
	except Exception as e:
		logger.warning(f"Oracle insert error ({dsn}): {e}")
	finally:
		try:
			if cur: cur.close()
			if conn: conn.close()
		except:
			pass

def get_full_history_from_local(patientno):
	user = os.getenv('LOCAL_ORACLE_USER')
	password = os.getenv('LOCAL_ORACLE_PASS')
	dsn = os.getenv('LOCAL_ORACLE_DSN')
	if not all([user, password, dsn]):
		raise ValueError("Missing Oracle DB credentials or DSN in environment variables.")
	connection = None
	cursor = None
	try:
		connection = oracledb.connect(user=user, password=password, dsn=dsn)
		cursor = connection.cursor()
		result = cursor.callfunc("get_pat_history", str, [patientno])
		return result
	except Exception as e:
		raise RuntimeError(f"Oracle DB error: {e}")
	finally:
		if cursor is not None:
			try:
				cursor.close()
			except:
				pass
		if connection is not None:
			try:
				connection.close()
			except:
				pass

@celery_app.task(bind=True)
def process_audio_task(self, rid, audio_path, speech_engine, processing_type, user_id):
	transcript = ""
	summary = ""
	final_transcript_to_return = ""
	final_summary_to_return = ""
	conn = None
	try:
		logger.info(f"🎙️ Celery task: Starting STT for recording ID {rid} using engine: {speech_engine}")
		try:
			if speech_engine == 'vosk':
				transcript = vosk_stt(audio_path)
			elif speech_engine.startswith('openai-'):
				if not openai_client:
					raise RuntimeError("OpenAI key not configured")
				with open(audio_path, 'rb') as af:
					resp = openai_client.audio.transcriptions.create(file=af, model="whisper-1")
				transcript = resp.text
				logger.info(f"DEBUG: Raw Whisper transcript for {rid}: '{transcript}'")
				logger.info(f"DEBUG: Cleaned Whisper transcript for {rid}: '{transcript}'")
			else:
				transcript = google_stt(audio_path)
		except Exception as e:
			tb = traceback.extract_tb(e.__traceback__)[-1]
			line_no = tb.lineno
			logger.warning(f"STT error in Celery task (line {line_no}): {e}")
			transcript = ""

		if not transcript:
			logger.info(f"🎙️ Celery task: STT failed or empty, attempting Whisper fallback for {rid}.")
			try:
				if not openai_client:
					raise RuntimeError("OpenAI key not configured")
				with open(audio_path, 'rb') as af:
					resp = openai_client.audio.transcriptions.create(file=af, model="whisper-1")
				transcript = resp.text
				logger.info(f"DEBUG: Fallback Raw Whisper transcript for {rid}: '{transcript}'")
				transcript = clean_transcript(transcript)
				logger.info(f"DEBUG: Fallback Cleaned transcript for {rid}: '{transcript}'")
			except Exception as e:
				tb = traceback.extract_tb(e.__traceback__)[-1]
				line_no = tb.lineno
				logger.warning(f"Fallback Whisper error in Celery task (line {line_no}): {e}")
				transcript = "STT_ERROR: Could not transcribe audio."

		if "STT_ERROR" not in transcript:
			logger.info(f"🤖 Celery task: Sending transcript to ChatGPT for {rid}.")
			prompt = (
				SUMMARY_TMPL.format(transcript=transcript)
				if processing_type == 'summary'
				else DIAGNOSIS_TMPL.format(transcript=transcript)
			)
			try:
				if not openai_client:
					raise RuntimeError("OpenAI key not configured")
				ch = openai_client.chat.completions.create(
					model='gpt-3.5-turbo',
					messages=[{'role': 'user', 'content': prompt}],
					temperature=0.2
				)
				summary = ch.choices[0].message.content.strip()
				logger.info(f"DEBUG: ChatGPT summary for {rid}: '{summary}'")
			except Exception as e:
				logger.warning(f"ChatGPT error in Celery task for {rid}: {e}")
				summary = "CHATGPT_ERROR: Could not generate summary."
		else:
			summary = "NO_TRANSCRIPT_SUMMARY"

		conn = get_db_connection_for_celery()
		is_invalid_case = (
			not transcript
			or summary == 'Not valid transcript'
			or "STT_ERROR" in transcript
			or "CHATGPT_ERROR" in summary
			or "NO_TRANSCRIPT_SUMMARY" in summary
		)

		is_non_medical_case = False
		if not is_invalid_case and is_non_medical(transcript):
			is_non_medical_case = True

		logger.info(f"DEBUG: is_invalid_case for {rid}: {is_invalid_case}, is_non_medical_case: {is_non_medical_case}")
		if is_invalid_case or is_non_medical_case:
			final_transcript_to_return = "Not Valid"
			final_summary_to_return = "This input does not appear to contain medical content."
			if transcript and (summary == 'Not valid transcript' or "STT_ERROR" in transcript or is_non_medical_case):
				try:
					conn.execute("INSERT INTO un_wanted (bad_text) VALUES (?)", (transcript,))
					conn.commit()
					logger.info(f"Recorded unwanted or non-medical transcript for {rid}.")
				except Exception as e:
					logger.warning(f"Error inserting into un_wanted from Celery task for {rid}: {e}")
		else:
			final_transcript_to_return = transcript
			final_summary_to_return = inject_codes(summary)

		try:
			conn.execute("INSERT INTO transcripts (rec_id, text, summary) VALUES (?, ?, ?)", (rid, transcript, summary))
			conn.commit()
			logger.info(f"Inserted transcript and summary for {rid} into DB.")
		except Exception as e:
			logger.warning(f"Error inserting into transcripts from Celery task for {rid}: {e}")

		try:
			conn.execute("UPDATE users SET usage_count = usage_count + 1 WHERE id = ?", (user_id,))
			conn.commit()
			logger.info(f"User {user_id} usage count updated for {rid}.")
		except Exception as e:
			logger.warning(f"Error updating usage count for user {user_id} in Celery task for {rid}: {e}")

		if os.path.exists(audio_path):
			try:
				os.remove(audio_path)
				logger.info(f"Deleted audio file: {audio_path}")
			except Exception:
				pass

		return {"transcript": final_transcript_to_return, "summary": final_summary_to_return}

	except Exception as e:
		exc_type = type(e).__name__
		exc_msg = str(e)
		trace = traceback.format_exc()
		logger.error(f"Unhandled error in process_audio_task for {rid}: {exc_type}: {exc_msg}", exc_info=True)
		self.update_state(state='FAILURE', meta={'exc_type': exc_type, 'exc_msg': exc_msg, 'traceback': trace})
		raise

@app.route('/cancel')
def cancel():
	if 'user_id' not in session:
		return redirect(url_for('login'))
	if session.get('is_paid') == 1:
		return redirect(url_for('index'))
	return render_template('cancel.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
	if request.method == 'POST':
		email = request.form['email']
		password = request.form['password']
		confirm_password = request.form['confirm_password']
		if not is_valid_email(email):
			flash("❌ Invalid email address format.", "danger")
			return redirect(url_for('register'))
		if len(password) < 8 or not any(c.isupper() for c in password) or not any(c.isdigit() for c in password):
			flash("❌ Password must be at least 8 characters, include a number and a capital letter.", "danger")
			return redirect(url_for('register'))
		if password != confirm_password:
			flash("❌ Passwords do not match.", "danger")
			return redirect(url_for('register'))
		try:
			hashed_password = generate_password_hash(password)
			with get_db() as conn:
				conn.execute(
					"INSERT INTO users (email, password, is_paid, usage_count, is_verified) VALUES (?, ?, 0, 0, 0)",
					(email, hashed_password)
				)
				user = conn.execute(
					"SELECT * FROM users WHERE email = ?",
					(email,)
				).fetchone()
				if user:
					session['user_id'] = user['id']
					session['is_paid'] = user['is_paid']
					return redirect('/payment')
		except sqlite3.IntegrityError:
			flash("❌ Email already registered.", "danger")
			return redirect(url_for('register'))
	return render_template('register.html')

@app.route('/')
def index():
	if 'user_id' not in session:
		return redirect(url_for('login'))
	if session.get('is_paid') == 0:
		return redirect(url_for('payment_page'))
	return render_template('index.html')

@app.route('/payment')
def payment_page():
	if 'user_id' not in session:
		return redirect(url_for('login'))
	if session.get('is_paid') == 1:
		return redirect(url_for('index'))
	return render_template('payment_required.html', stripe_public_key=STRIPE_PUBLIC_KEY)

@app.route('/success')
def success():
	user_id = session.get('user_id')
	if not user_id:
		return redirect(url_for('login'))
	try:
		conn = get_db()
		conn.execute("UPDATE users SET is_paid = 1 WHERE id = ?", (user_id,))
		conn.commit()
		session['is_paid'] = 1
	except Exception as e:
		logger.error(f"Failed to update payment status for user {user_id}: {e}")
	finally:
		if 'db' in g:
			db = g.pop('db', None)
			if db is not None:
				db.close()
	return redirect(url_for('index'))

@app.route('/create-checkout-session', methods=['POST'])
def create_checkout_session():
	if 'user_id' not in session:
		return jsonify(error='User not logged in'), 401
	conn = get_db()
	user = conn.execute("SELECT email FROM users WHERE id = ?", (session['user_id'],)).fetchone()
	conn.close()
	if not user:
		return jsonify(error='User not found'), 404
	try:
		checkout_session = stripe.checkout.Session.create(
			payment_method_types=['card'],
			line_items=[{
				'price_data': {
					'currency': 'usd',
					'unit_amount': 1000,
					'product_data': {'name': 'Diagnovoice Subscription'},
				},
				'quantity': 1,
			}],
			mode='payment',
			customer_email=user['email'],
			success_url=url_for('success', _external=True),
			cancel_url=url_for('cancel', _external=True),
			metadata={'user_id': session['user_id']}
		)
		return jsonify(session_id=checkout_session.id, url=checkout_session.url), 200
	except stripe.error.StripeError as e:
		logger.error(f"Stripe checkout error: {e}")
		return jsonify(error='Payment initialization failed'), 500

@app.route('/pat_history')
def patient_history_page():
	if 'user_id' not in session:
		return redirect(url_for('login'))
	if session.get('is_paid') == 0:
		return redirect(url_for('payment_page'))
	return render_template('pat_history.html')

@app.route('/api/patient_history', methods=['POST'])
def summarize_patient_history():
	data = request.get_json()
	patientno = data.get('patientno')
	if not patientno:
		return jsonify(error='No patient number provided'), 400
	try:
		full_history = get_full_history_from_local(patientno)
	except Exception as e:
		return jsonify(error=f"Failed to retrieve history: {str(e)}"), 500
	try:
		prompt = ("Please summarize the following patient history in a concise, "
				"medically structured format:\n\n" + full_history)
		if not openai_client:
			raise RuntimeError("OpenAI key not configured")
		response = openai_client.chat.completions.create(
			model="gpt-3.5-turbo",
			messages=[{"role": "user", "content": prompt}],
			max_tokens=800,
			temperature=0.3
		)
		summary = response.choices[0].message.content.strip()
		return jsonify(summary=summary)
	except Exception as e:
		return jsonify(error=f"ChatGPT summarization failed: {str(e)}"), 500

@app.route('/api/upload', methods=['POST'])
def upload():
	user_id = session.get('user_id')
	if not user_id:
		return jsonify(error='User not logged in'), 401
	conn = get_db()
	user = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
	conn.close()
	if not user:
		return jsonify(error='User not found'), 404
	if user['is_paid'] == 0 and user.get('usage_count', 0) >= 5:
		return jsonify(error='Free usage limit reached. Please upgrade.'), 403
	f = request.files.get('audio')
	if not f:
		return jsonify(error='No audio file provided'), 400
	rid = str(uuid.uuid4())
	filename = f"{rid}.webm"
	path = os.path.join(UPLOAD_DIR, filename)
	if not os.path.exists(UPLOAD_DIR):
		os.makedirs(UPLOAD_DIR)
	f.save(path)
	logger.info(f"Audio file saved to: {path}")
	speech_engine = request.form.get('speechEngine', 'openai-large')
	processing_type = request.form.get('processingType', 'summary')
	try:
		logger.info(f"Dispatching audio processing task for {rid} to Celery and waiting for result.")
		task = process_audio_task.delay(rid, path, speech_engine, processing_type, user_id)
		result_data = task.get(timeout=300)
		if task.state == 'SUCCESS':
			transcript = result_data.get('transcript', 'No transcript available.')
			summary = result_data.get('summary', 'No summary available.')
			logger.info(f"Celery task for {rid} succeeded. Returning results.")
			return jsonify(message="Audio processed successfully", recording_id=rid, transcript=transcript, summary=summary), 200
		else:
			error_message = f"Celery task for {rid} failed with state: {task.state}"
			if task.info and 'exc' in task.info:
				error_message += f" Error: {str(task.info['exc'])}"
			logger.error(error_message)
			return jsonify({'error': error_message}), 500
	except Exception as e:
		logger.error(f"Failed to process audio for {rid}: {str(e)}")
		return jsonify({'error': f'Failed to process audio: {str(e)}'}), 500
	finally:
		if os.path.exists(path):
			os.remove(path)
			logger.info(f"Deleted audio file: {path}")

@app.route('/api/oldupload', methods=['POST'])
def oldupload():
	user_id = session.get('user_id')
	if not user_id:
		return jsonify(error='User not logged in'), 401
	conn = get_db()
	user = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
	conn.close()
	if not user:
		return jsonify(error='User not found'), 404
	if user['is_paid'] == 0 and user.get('usage_count', 0) >= 5:
		return jsonify(error='Free usage limit reached. Please upgrade.'), 403
	f = request.files.get('audio')
	if not f:
		return jsonify(error='No audio file provided'), 400
	rid = str(uuid.uuid4())
	filename = f"{rid}.webm"
	path = os.path.join(UPLOAD_DIR, filename)
	f.save(path)
	speech_engine = request.form.get('speechEngine', 'google')
	processing_type = request.form.get('processingType', 'diagnosis')
	logger.info(f"Dispatching audio processing task for {rid} to Celery.")
	task = process_audio_task.delay(rid, path, speech_engine, processing_type, user_id)
	return jsonify(recording_id=rid, message="Audio received and processing started.", task_id=task.id), 202

@app.route('/api/get_result/<recording_id>', methods=['GET'], endpoint='get_result_api')
def get_result(recording_id):
	task = celery_app.AsyncResult(recording_id)
	if task.state == 'PENDING':
		response = {'state': task.state, 'status': 'Processing...'}
	elif task.state == 'PROGRESS':
		response = {'state': task.state, 'status': 'Processing...'}
	elif task.state == 'SUCCESS':
		response = {'state': task.state, 'status': 'Task completed!', 'result': task.result}
	elif task.state == 'FAILURE':
		response = {'state': task.state, 'status': str(task.info.get('exc', 'An error occurred.')), 'traceback': task.info.get('traceback', 'No traceback available.')}
	else:
		response = {'state': task.state, 'status': 'Unknown state'}
	return jsonify(response)

@app.route('/api/resend', methods=['POST'])
def resend():
	text = request.form.get('text')
	ctype = request.form.get('type')
	processing_type = request.form.get('processingType', 'diagnosis')
	if not text:
		return jsonify(error='No text provided'), 400
	prompt = SUMMARY_TMPL.format(transcript=text) if processing_type == 'summary' else DIAGNOSIS_TMPL.format(transcript=text)
	try:
		if not openai_client:
			raise RuntimeError("OpenAI key not configured")
		ch = openai_client.chat.completions.create(model='gpt-3.5-turbo', messages=[{'role':'user','content':prompt}], temperature=0.2)
		out = ch.choices[0].message.content.strip()
		out = inject_codes(out)
		return jsonify(summary=out) if ctype=='transcript' else jsonify(response=out)
	except Exception as e:
		logger.error(f"Resend error: {e}")
		return jsonify(error='Failed to process with ChatGPT'), 500

@app.route('/uploads/<path:fn>')
def serve_file(fn):
	filename = secure_filename(fn)
	file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
	if not os.path.exists(file_path):
		abort(404)
	return send_from_directory(app.config['UPLOAD_FOLDER'], filename, cache_timeout=3600)

@app.errorhandler(404)
def handle_404(e):
	if request.path.startswith('/.well-known/'):
		return '', 204
	return jsonify(error='Not Found'), 404

@app.route('/.well-known/pki-validation/<path:fn>')
def serve_val(fn):
	filename = secure_filename(fn)
	directory = os.path.join(app.root_path, 'static', '.well-known', 'pki-validation')
	file_path = os.path.join(directory, filename)
	if not os.path.exists(file_path):
		abort(404)
	return send_from_directory(directory, filename, cache_timeout=86400)

@app.route('/create-portal-session', methods=['POST'])
def create_portal_session():
	user_id = session.get('user_id')
	if not user_id:
		return redirect('/login')
	conn = get_db()
	user = conn.execute("SELECT email FROM users WHERE id = ?", (user_id,)).fetchone()
	conn.close()
	if not user:
		return redirect('/login')
	try:
		portal_session = stripe.billing_portal.Session.create(customer_email=user['email'], return_url='https://diagnovoice.app/')
		return redirect(portal_session.url)
	except Exception as e:
		logger.error(f"Error creating portal session: {e}")
		return "An error occurred while creating billing portal session.", 500

# Email helpers

def send_verification_email_namecheap(email, token):
	try:
		msg = MIMEMultipart('alternative')
		msg['From'] = f"{FROM_NAME} <{FROM_EMAIL}>"
		msg['To'] = email
		msg['Subject'] = 'Activate Your DiagnoVoice Account'
		verification_url = f"{SITE_URL}/verify-email?token={token}"
		text_body = f"""
Hello,

Thank you for registering with DiagnoVoice!

To activate your account, please click on the following link:
{verification_url}

This link is valid for 24 hours only.

If you did not create this account, please ignore this message.

Best regards,
DiagnoVoice Team

---
Technical Support: support@diagnovoice.app
Sales: sales@diagnovoice.app
		"""
		html_body = f"""
<!DOCTYPE html>
<html lang="en">
<head>
	<meta charset="UTF-8">
	<meta name="viewport" content="width=device-width, initial-scale=1.0">
	<title>Activate Your Account</title>
</head>
<body>
	<p>Activate your account:</p>
	<p><a href="{verification_url}">{verification_url}</a></p>
</body>
</html>
		"""
		part1 = MIMEText(text_body, 'plain', 'utf-8')
		part2 = MIMEText(html_body, 'html', 'utf-8')
		msg.attach(part1)
		msg.attach(part2)
		server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
		server.starttls()
		server.login(SMTP_USERNAME, SMTP_PASSWORD)
		text = msg.as_string()
		server.sendmail(FROM_EMAIL, email, text)
		server.quit()
		logger.info(f"Verification email sent to {email} via Namecheap")
		return True
	except Exception as e:
		logger.error(f"Failed to send verification email to {email} via Namecheap: {e}")
		return False

def send_welcome_email_namecheap(email):
	try:
		msg = MIMEMultipart('alternative')
		msg['From'] = f"{FROM_NAME} <{FROM_EMAIL}>"
		msg['To'] = email
		msg['Subject'] = 'Welcome to DiagnoVoice! 🎉'
		text_body = f"""
Welcome to DiagnoVoice!

Your account has been successfully activated. You can now enjoy all our services.

Login to your account: {SITE_URL}/login
		"""
		html_body = f"""
<!DOCTYPE html>
<html lang="en">
<head>
	<meta charset="UTF-8">
	<meta name="viewport" content="width=device-width, initial-scale=1.0">
	<title>Welcome</title>
</head>
<body>
	<p>Your account has been successfully activated!</p>
	<p><a href="{SITE_URL}/login">Get Started</a></p>
</body>
</html>
		"""
		part1 = MIMEText(text_body, 'plain', 'utf-8')
		part2 = MIMEText(html_body, 'html', 'utf-8')
		msg.attach(part1)
		msg.attach(part2)
		server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
		server.starttls()
		server.login(SMTP_USERNAME, SMTP_PASSWORD)
		text = msg.as_string()
		server.sendmail(FROM_EMAIL, email, text)
		server.quit()
		logger.info(f"Welcome email sent to {email} via Namecheap")
		return True
	except Exception as e:
		logger.error(f"Failed to send welcome email to {email} via Namecheap: {e}")
		return False

def send_password_reset_email_namecheap(email, reset_token):
	try:
		msg = MIMEMultipart('alternative')
		msg['From'] = f"{FROM_NAME} <{FROM_EMAIL}>"
		msg['To'] = email
		msg['Subject'] = 'Password Reset - DiagnoVoice'
		reset_url = f"{SITE_URL}/reset-password?token={reset_token}"
		text_body = f"""
Password Reset Request

A password reset has been requested for your DiagnoVoice account.

To create a new password, please click on the following link:
{reset_url}

This link is valid for 1 hour only.

If you did not request a password reset, please ignore this message.

Best regards,
DiagnoVoice Team
		"""
		html_body = f"""
<!DOCTYPE html>
<html lang="en">
<head>
	<meta charset="UTF-8">
	<meta name="viewport" content="width=device-width, initial-scale=1.0">
	<title>Password Reset</title>
</head>
<body>
	<p>A password reset has been requested for your DiagnoVoice account.</p>
	<p><a href="{reset_url}">Create New Password</a></p>
</body>
</html>
		"""
		part1 = MIMEText(text_body, 'plain', 'utf-8')
		part2 = MIMEText(html_body, 'html', 'utf-8')
		msg.attach(part1)
		msg.attach(part2)
		server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
		server.starttls()
		server.login(SMTP_USERNAME, SMTP_PASSWORD)
		text = msg.as_string()
		server.sendmail(FROM_EMAIL, email, text)
		server.quit()
		logger.info(f"Password reset email sent to {email} via Namecheap")
		return True
	except Exception as e:
		logger.error(f"Failed to send password reset email to {email} via Namecheap: {e}")
		return False

def test_namecheap_email():
	try:
		server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
		server.starttls()
		server.login(SMTP_USERNAME, SMTP_PASSWORD)
		server.quit()
		print("✅ Successfully connected to Namecheap server!")
		return True
	except Exception as e:
		print(f"❌ Failed to connect to Namecheap server: {e}")
		return False

def generate_verification_token():
	return secrets.token_urlsafe(32)

# Routes for verification
@app.route('/resend-verification', methods=['GET', 'POST'])
def resend_verification():
	if request.method == 'POST':
		email = request.form.get('email')
		if not email or not is_valid_email(email):
			flash('Please enter a valid email address', 'error')
			return render_template('resend_verification.html')
		conn = get_db()
		user = conn.execute("SELECT id, is_verified FROM users WHERE email = ?", (email,)).fetchone()
		if not user:
			flash('Email address not found. Please register first.', 'error')
			return render_template('resend_verification.html')
		if user['is_verified']:
			flash('Account is already verified. You can login now.', 'info')
			return redirect('/login')
		try:
			verification_token = generate_verification_token()
			logger.info(f"Generated verification_token: {verification_token}")
			token_expires = datetime.now() + timedelta(hours=24)
			logger.info(f"Token expires at: {token_expires}")
			conn.execute("""UPDATE users SET verification_token = ?, token_expires = ? WHERE id = ?""", (verification_token, token_expires.isoformat(), user['id']))
			conn.commit()
			if send_verification_email_namecheap(email, verification_token):
				flash('Verification email sent! Please check your inbox.', 'success')
			else:
				flash('Failed to send email. Please try again later.', 'error')
		except Exception as e:
			logger.error(f"Error resending verification for {email}: {e}")
			flash('An error occurred. Please try again.', 'error')
	return render_template('resend_verification.html')

@app.route('/verify-email')
def verify_email():
	token = request.args.get('token')
	if not token:
		flash('Invalid verification link', 'error')
		return redirect('/login')
	conn = get_db()
	user = conn.execute("""SELECT id, email, token_expires, is_verified FROM users WHERE verification_token = ?""", (token,)).fetchone()
	if not user:
		flash('Invalid or expired verification link. <a href="/resend-verification">Request new link</a>', 'error')
		return redirect('/login')
	if user['is_verified']:
		flash('Account is already verified', 'info')
		return redirect('/login')
	if datetime.now() > datetime.fromisoformat(user['token_expires']):
		flash('Verification link has expired. <a href="/resend-verification">Request new link</a>', 'error')
		return redirect('/resend-verification')
	try:
		conn.execute("""UPDATE users SET is_verified = 1, verification_token = NULL, token_expires = NULL WHERE id = ?""", (user['id'],))
		conn.commit()
		send_welcome_email_namecheap(user['email'])
		flash('Your account has been successfully verified! You can now login.', 'success')
		return redirect('/login')
	except Exception as e:
		logger.error(f"Error verifying user {user['email']}: {e}")
		flash('An error occurred while verifying your account. Please try again.', 'error')
		return redirect('/login')

@app.route('/login', methods=['GET', 'POST'])
def login():
	if request.method == 'POST':
		email = request.form.get('email')
		password = request.form.get('password')
		if not email or not password:
			flash('Please enter email and password', 'error')
			return render_template('login.html')
		if not is_valid_email(email):
			flash('Invalid email format', 'error')
			return render_template('login.html')
		conn = get_db()
		user = conn.execute("SELECT id, email, password, is_paid, is_verified FROM users WHERE email = ?", (email,)).fetchone()
		if user and check_password_hash(user['password'], password):
			if not user['is_verified']:
				flash('Please verify your email first. <a href="/resend-verification">Resend verification link</a>', 'warning')
				return render_template('login.html')
			session['user_id'] = user['id']
			session['user_email'] = user['email']
			session['is_paid'] = user['is_paid']
			logger.info(f"User {email} logged in successfully")
			return redirect('/')
		else:
			flash('Invalid email or password', 'error')
			logger.warning(f"Failed login attempt for {email}")
	return render_template('login.html')

@app.route('/logout')
def logout():
	user_email = session.get('user_email', 'Unknown')
	session.clear()
	logger.info(f"User {user_email} logged out")
	flash('Successfully logged out', 'info')
	return redirect('/login')

@app.route('/profile')
def profile():
	user_id = session.get('user_id')
	if not user_id:
		return redirect('/login')
	conn = get_db()
	user = conn.execute("SELECT email, is_paid, usage_count FROM users WHERE id = ?", (user_id,)).fetchone()
	if not user:
		session.clear()
		return redirect('/login')
	return render_template('profile.html', user=user)

from functools import wraps

def login_required(f):
	@wraps(f)
	def decorated_function(*args, **kwargs):
		if 'user_id' not in session:
			return redirect('/login')
		return f(*args, **kwargs)
	return decorated_function

if __name__ == '__main__':
	with app.app_context():
		init_db()
	logger.info("Starting Flask application with Waitress...")
	serve(app, host='0.0.0.0', port=5000, max_request_body_size=max_upload_mb * 1024 * 1024)