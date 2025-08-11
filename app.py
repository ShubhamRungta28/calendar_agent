import os
import logging
import json
from typing import Optional, List
from datetime import datetime, timedelta, timezone
import google.generativeai as genai
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash

# Google API imports
import pickle
import base64
from email.mime.text import MIMEText
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Pydantic for data modeling
from pydantic import BaseModel, Field

# Flask for the web server and database
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from functools import wraps

# --- Basic Setup ---
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Flask App Initialization ---
app = Flask(__name__)
app.config['SECRET_KEY'] = os.urandom(24)
DATABASE_URL = os.environ.get('DATABASE_URL')
if DATABASE_URL and DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URL or 'sqlite:///users.db'app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- Gemini & Google API Configuration ---
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key: raise ValueError("GOOGLE_API_KEY not found")
genai.configure(api_key=api_key)
model_name = "gemini-1.5-flash-latest"
SCOPES = [
    'https://www.googleapis.com/auth/calendar.events',
    'https://www.googleapis.com/auth/gmail.send'
]

# --- Database Models ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    events = db.relationship('Event', backref='owner', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# --- NEW: Event table to store events locally ---
class Event(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    start_time = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    google_calendar_link = db.Column(db.String(255), nullable=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)


# --- Pydantic Data Models (Unchanged) ---
class EventExtraction(BaseModel):
    description: str = Field(description="The original, unmodified user input text.")
    is_calendar_event: bool = Field(description="Whether this text describes a calendar event.")
    confidence_score: float = Field(description="Confidence score between 0 and 1.")

class EventDetails(BaseModel):
    name: str = Field(description="A concise name for the event.")
    date: str = Field(description="The specific date and time of the event in ISO 8601 format.")
    duration_minutes: int = Field(description="Expected duration of the event in minutes.")
    participants: Optional[List[str]] = Field(default=None, description="A list of participant email addresses, if mentioned.")

# --- Login Required Decorator ---
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session: return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# --- Core AI and API Functions (Unchanged) ---
def _call_gemini_and_get_args(prompt: str, tool: BaseModel, system_instruction: str) -> Optional[dict]:
    try:
        tool_config = {'function_calling_config': {'mode': 'ANY', 'allowed_function_names': [tool.__name__]}}
        model = genai.GenerativeModel(model_name=model_name, tools=[tool], tool_config=tool_config, system_instruction=system_instruction)
        response = model.generate_content(prompt)
        function_call = response.candidates[0].content.parts[0].function_call
        return {key: value for key, value in function_call.args.items()}
    except Exception as e:
        logger.error(f"Error calling Gemini with tool {tool.__name__}: {e}")
        return None

def extract_event_info(user_input: str) -> Optional[EventExtraction]:
    today = datetime.now()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."
    args = _call_gemini_and_get_args(prompt=user_input, tool=EventExtraction, system_instruction=f"{date_context} Analyze if the text describes a calendar event.")
    return EventExtraction(**args) if args else None

def parse_event_details(description: str) -> Optional[EventDetails]:
    today = datetime.now()
    date_context = f"Today is {today.strftime('%A, %B %d, %Y')}."
    system_instruction = (f"You are a date calculation expert. The current date is {date_context}. You MUST calculate the full, absolute date and time from any relative user input. The final 'date' field MUST be a valid ISO 8601 string. If no event name is given, use 'Meeting' as the default.")
    args = _call_gemini_and_get_args(prompt=description, tool=EventDetails, system_instruction=system_instruction)
    return EventDetails(**args) if args else None
    
def get_google_api_creds():
    if 'user_id' not in session: return None 
    user_id = session['user_id']
    token_file = f'token_{user_id}.pickle'
    creds = None
    if os.path.exists(token_file):
        with open(token_file, 'rb') as token: creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open(token_file, 'wb') as token: pickle.dump(creds, token)
    return creds

def schedule_google_calendar_event(event_details: EventDetails, creds) -> Optional[dict]:
    try:
        service = build('calendar', 'v3', credentials=creds)
        event_start_dt = datetime.fromisoformat(event_details.date)
        event_end_dt = event_start_dt + timedelta(minutes=event_details.duration_minutes)
        event = {'summary': event_details.name, 'start': {'dateTime': event_start_dt.isoformat(), 'timeZone': 'Asia/Kolkata'}, 'end': {'dateTime': event_end_dt.isoformat(), 'timeZone': 'Asia/Kolkata'}}
        created_event = service.events().insert(calendarId='primary', body=event).execute()
        return {'id': created_event.get('id'), 'link': created_event.get('htmlLink')}
    except Exception as e:
        logger.error(f"Failed to create Google Calendar event: {e}")
        return None

def add_attendees_and_notify(event_id: str, event_details: dict, emails: List[str], creds):
    try:
        cal_service = build('calendar', 'v3', credentials=creds)
        event = cal_service.events().get(calendarId='primary', eventId=event_id).execute()
        event['attendees'] = [{'email': email} for email in emails]
        cal_service.events().update(calendarId='primary', eventId=event_id, body=event, sendNotifications=True).execute()
        gmail_service = build('gmail', 'v1', credentials=creds)
        message_text = f"Hello,\n\nThis is a confirmation for your event: '{event_details['name']}' on {event_details['date']}.\n\nBest,\nYour AI Assistant"
        message = MIMEText(message_text)
        message['to'] = ", ".join(emails)
        message['subject'] = f"Invitation: {event_details['name']}"
        encoded_message = base64.urlsafe_b64encode(message.as_bytes()).decode()
        gmail_service.users().messages().send(userId="me", body={'raw': encoded_message}).execute()
        return True
    except Exception as e:
        logger.error(f"Error in add_attendees_and_notify: {e}")
        return False

# --- UPDATED: Function to get events from the LOCAL DATABASE ---
def get_weekly_local_events() -> List[dict]:
    if 'user_id' not in session: return []
    user_id = session['user_id']
    
    now = datetime.now(timezone.utc)
    start_of_week = now - timedelta(days=now.weekday())
    start_of_week = start_of_week.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_week = start_of_week + timedelta(days=7)

    user_events = Event.query.filter(
        Event.user_id == user_id,
        Event.start_time >= start_of_week,
        Event.start_time < end_of_week
    ).order_by(Event.start_time).all()
    
    formatted_events = []
    for event in user_events:
        formatted_events.append({
            'summary': event.name,
            'start': event.start_time.isoformat(), # Send as ISO string
            'link': event.google_calendar_link or '#' # Provide link if it exists
        })
    logger.info(f"Fetched {len(formatted_events)} local events for user {user_id}.")
    return formatted_events

# --- Flask Routes ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = User.query.filter_by(username=request.form['username']).first()
        if user and user.check_password(request.form['password']):
            session['user_id'] = user.id
            return redirect(url_for('serve_index'))
        else: flash('Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        if User.query.filter_by(username=request.form['username']).first():
            flash('Username already exists')
        else:
            new_user = User(username=request.form['username'])
            new_user.set_password(request.form['password'])
            db.session.add(new_user)
            db.session.commit()
            flash('Registration successful! Please log in.')
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash('You have been logged out.')
    return redirect(url_for('login'))

@app.route('/')
@login_required
def serve_index():
    return render_template('index.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/get_events')
@login_required
def get_events_endpoint():
    # This endpoint now fetches from the local database
    events = get_weekly_local_events()
    return jsonify(events)

@app.route('/schedule', methods=['POST'])
@login_required
def schedule():
    user_input = request.json.get('text')
    initial_extraction = extract_event_info(user_input)
    if not initial_extraction or not initial_extraction.is_calendar_event or initial_extraction.confidence_score < 0.7:
        return jsonify({'message': "This doesn't seem to be a calendar request."})
    
    event_details = parse_event_details(initial_extraction.description)
    if not event_details: return jsonify({'message': "I couldn't understand all the details."})

    # --- NEW: Save event to local database ---
    new_event = Event(
        name=event_details.name,
        start_time=datetime.fromisoformat(event_details.date),
        duration_minutes=event_details.duration_minutes,
        user_id=session['user_id']
    )
    db.session.add(new_event)
    db.session.commit()
    logger.info(f"Saved event '{event_details.name}' to local database for user {session['user_id']}.")

    event_details_dict = event_details.model_dump()
    event_details_dict['local_event_id'] = new_event.id # Pass local ID for next step
    
    return jsonify({
        'message': f"Okay, I've scheduled '{event_details.name}'. Do you want to add this to your Google Calendar and send email notifications?",
        'action_required': 'get_google_confirmation',
        'event_details': event_details_dict
    })

@app.route('/confirm_email', methods=['POST'])
@login_required
def confirm_email():
    data = request.json
    user_response = data.get('text', '').lower()
    event_details = data.get('event_details')
    
    # This is the first step: user says "yes" or "no" to Google Calendar sync
    if event_details.get('action_step') != 'awaiting_emails':
        if 'yes' in user_response or 'sure' in user_response or 'ok' in user_response:
            creds = get_google_api_creds()
            if not creds:
                return jsonify({'message': "I couldn't connect to your Google Account. Please try logging out and back in."})
            
            # Re-create Pydantic model for the function
            event_details_model = EventDetails(**event_details)
            created_event_info = schedule_google_calendar_event(event_details_model, creds)

            if not created_event_info:
                return jsonify({'message': "I failed to add the event to your Google Calendar."})

            # Update local event with Google Calendar link
            local_event = Event.query.get(event_details['local_event_id'])
            if local_event:
                local_event.google_calendar_link = created_event_info['link']
                db.session.commit()

            event_details['action_step'] = 'awaiting_emails'
            event_details['google_event_id'] = created_event_info['id']
            return jsonify({
                'message': "Great! It's on your Google Calendar. Now, please provide the participant emails, separated by commas.",
                'action_required': 'get_emails',
                'event_details': event_details
            })
        else: # User said "no"
            return jsonify({'message': "Okay, no problem. The event is saved in your dashboard!"})
    
    # This is the second step: user provides the emails
    else:
        emails = [email.strip() for email in user_response.split(',') if '@' in email]
        if not emails:
            event_details['action_step'] = 'awaiting_emails' 
            return jsonify({'message': "I don't see any valid emails. Please provide the emails.", 'action_required': 'get_emails', 'event_details': event_details})
        
        creds = get_google_api_creds()
        success = add_attendees_and_notify(event_details['google_event_id'], event_details, emails, creds)
        if success:
            return jsonify({'message': "All done! I've sent the email confirmations."})
        else:
            return jsonify({'message': "I added the event, but failed to send the emails."})

# --- Run the App ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(host='127.0.0.1', port=5000)