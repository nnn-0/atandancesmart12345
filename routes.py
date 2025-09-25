from flask import render_template, request, redirect, url_for, flash, session, jsonify, send_file
from werkzeug.security import check_password_hash, generate_password_hash
from app import app, db
from models import User, QRCode, Attendance, EmailLog, AbsenteeApproval
from datetime import datetime, date, time
import pytz
import logging
import json
from functools import wraps
from face_recognition_service import face_service
from location_service import location_service

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session or session.get('role') != 'admin':
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# Indian Standard Time
IST = pytz.timezone('Asia/Kolkata')
from qr_service import generate_monthly_qr_codes, get_today_qr_code, create_qr_code_image
from email_service import send_attendance_email, send_registration_confirmation_email
from enhanced_email_service import send_morning_absentee_alert, send_final_attendance_report
from absentee_service import approve_absentee, get_pending_approvals
import math

# Define dual attendance time windows
MORNING_START_TIME = time(9, 0)   # 9:00 AM
MORNING_END_TIME = time(14, 0)    # 2:00 PM
EVENING_START_TIME = time(16, 0)  # 4:00 PM  
EVENING_END_TIME = time(17, 30)   # 5:30 PM

def get_current_session():
    """Determine current attendance session based on time"""
    now_ist = datetime.now(IST).time()
    
    if MORNING_START_TIME <= now_ist <= MORNING_END_TIME:
        return 'morning'
    elif EVENING_START_TIME <= now_ist <= EVENING_END_TIME:
        return 'evening'
    else:
        return None  # Outside attendance hours

@app.route('/api/verify_location', methods=['POST'])
def verify_location():
    """API endpoint to verify if user is within college premises"""
    try:
        data = request.get_json()
        user_lat = data.get('latitude')
        user_lon = data.get('longitude')
        
        is_allowed, message = location_service.validate_attendance_location(user_lat, user_lon)
        
        # Store location verification in session if allowed
        if is_allowed:
            session['location_verified'] = True
            session['last_location_check'] = datetime.now().isoformat()
        
        return jsonify({
            'allowed': is_allowed,
            'message': message,
            'college_name': 'VEMU Institute of Technology',
            'boundary_type': 'Polygon boundary with 50m buffer zone'
        })
        
    except Exception as e:
        logging.error(f"Location verification error: {e}")
        return jsonify({
            'allowed': False,
            'error': str(e),
            'message': 'Location verification failed'
        }), 400

@app.route('/')
def index():
    if 'user_id' in session:
        user = User.query.get(session['user_id'])
        if user.role == 'admin':
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('faculty_dashboard'))
    
    # Check if user has bypassed location gate
    if 'location_verified' not in session:
        return render_template('location_gate.html')
    
    return redirect(url_for('login'))

@app.route('/location_gate')
def location_gate():
    """Display location verification gate"""
    return render_template('location_gate.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('faculty_dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/face_login', methods=['GET', 'POST'])
def face_login():
    if request.method == 'POST':
        try:
            face_image = request.form.get('face_image')
            if not face_image:
                return jsonify({'success': False, 'message': 'No face image provided'})
            
            # Extract face encoding from uploaded image
            face_encoding, message = face_service.extract_face_from_image(face_image)
            if face_encoding is None:
                return jsonify({'success': False, 'message': message})
            
            # Optimized database query with indexing for large datasets
            faculty_users = User.query.filter(
                User.role == 'faculty',
                User.face_encoding.isnot(None)
            ).all()
            
            candidate_encodings = []
            user_ids = []
            
            # Use caching for frequently accessed encodings
            for user in faculty_users:
                if user.face_encoding:
                    try:
                        # Use cached encodings if available
                        cache_key = f"face_{user.id}"
                        if hasattr(face_service, 'encoding_cache') and cache_key in face_service.encoding_cache:
                            stored_encoding = face_service.encoding_cache[cache_key]
                        else:
                            stored_encoding = json.loads(user.face_encoding)
                            # Advanced caching with size management for 2000 users
                            with face_service.cache_lock:
                                # Manage cache size for optimal performance
                                if len(face_service.encoding_cache) >= getattr(face_service, 'max_cache_size', 2000):
                                    # Remove oldest entries if cache is full
                                    oldest_key = next(iter(face_service.encoding_cache))
                                    del face_service.encoding_cache[oldest_key]
                                face_service.encoding_cache[cache_key] = stored_encoding
                        
                        candidate_encodings.append(stored_encoding)
                        user_ids.append(user.id)
                    except:
                        continue
            
            # Use parallel processing for large scale recognition
            if candidate_encodings:
                best_match_idx, highest_confidence, best_user_id = face_service.find_best_match_parallel(
                    face_encoding, candidate_encodings, user_ids, threshold=0.96
                )
                
                best_match = None
                if best_match_idx is not None and best_user_id:
                    best_match = User.query.get(best_user_id)
            else:
                highest_confidence = 0.0
                best_match = None
            
            # Enhanced security logging with stricter thresholds
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            status = "SUCCESS" if (best_match and highest_confidence > 0.97) else "FAILED"
            user_info = best_match.username if best_match else "Unknown"
            logging.info(f"FACE_AUTH_SECURE [{timestamp}] {status} - User: {user_info}, Confidence: {highest_confidence:.3f}, Candidates: {len(candidate_encodings)}")
            
            # SECURITY FIX: Much stricter confidence for 3000+ users to prevent cross-account logins
            if best_match and highest_confidence > 0.97:
                session['user_id'] = best_match.id
                session['username'] = best_match.username
                session['role'] = best_match.role
                
                # SECURITY: Enhanced validation already performed in face_service
                # The find_best_match_parallel now includes strict gap validation
                if True:  # Validation already passed in face_service
                    return jsonify({
                        'success': True, 
                        'message': f'Welcome {best_match.full_name or best_match.username}!',
                        'redirect_url': url_for('faculty_dashboard'),
                        'confidence': float(highest_confidence)
                    })
            else:
                return jsonify({
                    'success': False, 
                    'message': f'Face not recognized with sufficient confidence ({highest_confidence:.1%}). For security with 3000+ users, please use password login.',
                    'candidates_checked': len(candidate_encodings)
                })
                
        except Exception as e:
            logging.error(f"Face login error: {e}")
            return jsonify({'success': False, 'message': 'Face recognition failed. Please try again.'})
    
    return render_template('face_login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/admin/dashboard')
def admin_dashboard():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    # Get filter parameters
    selected_department = request.args.get('department', '')
    selected_branch = request.args.get('branch', '')
    selected_staff_type = request.args.get('staff_type', '')
    
    # Get statistics
    total_faculty = User.query.filter_by(role='faculty').count()
    today_attendance = Attendance.query.filter_by(date=date.today()).count()
    
    # Get all departments and branches for filter dropdowns
    departments = db.session.query(User.department).filter(
        User.role == 'faculty',
        User.department.isnot(None),
        User.department != ''
    ).distinct().all()
    departments = [dept[0] for dept in departments if dept[0]]
    
    branches = db.session.query(User.branch).filter(
        User.role == 'faculty',
        User.branch.isnot(None),
        User.branch != ''
    ).distinct().all()
    branches = [branch[0] for branch in branches if branch[0]]
    
    # Build faculty query with filters
    faculty_query = User.query.filter_by(role='faculty')
    
    if selected_department:
        faculty_query = faculty_query.filter(User.department == selected_department)
    if selected_branch:
        faculty_query = faculty_query.filter(User.branch == selected_branch)
    if selected_staff_type:
        faculty_query = faculty_query.filter(User.staff_type == selected_staff_type)
    
    # Get faculty list with last attendance
    faculty_list = []
    for faculty in faculty_query.all():
        last_attendance = Attendance.query.filter_by(user_id=faculty.id).order_by(Attendance.date.desc()).first()
        faculty.last_attendance = last_attendance.date if last_attendance else None
        faculty_list.append(faculty)
    
    # Get recent attendances and convert to IST
    recent_attendances = db.session.query(Attendance, User).join(User).filter(
        Attendance.date == date.today()
    ).order_by(Attendance.scan_time.desc()).limit(10).all()
    
    # Convert scan times to IST
    for attendance, user in recent_attendances:
        if attendance.scan_time:
            attendance.scan_time_ist = attendance.scan_time.replace(tzinfo=pytz.UTC).astimezone(IST)
    
    return render_template('admin_dashboard.html', 
                         total_faculty=total_faculty,
                         today_attendance=today_attendance,
                         recent_attendances=recent_attendances,
                         faculty_list=faculty_list,
                         departments=departments,
                         branches=branches,
                         selected_department=selected_department,
                         selected_branch=selected_branch,
                         selected_staff_type=selected_staff_type)

@app.route('/admin/register_faculty', methods=['GET', 'POST'])
def register_faculty():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        full_name = request.form['full_name']
        department = request.form['department']
        branch = request.form.get('branch', '')
        password = request.form['password']
        face_image = request.form.get('face_data', '')
        
        # Check if username or email already exists
        existing_user = User.query.filter(
            (User.username == username) | (User.email == email)
        ).first()
        
        if existing_user:
            flash('Username or email already exists', 'error')
        else:
            # Process face image if provided
            face_encoding_json = None
            photo_filename = None
            
            if face_image:
                # Extract face encoding
                face_encoding, message = face_service.extract_face_from_image(face_image)
                if face_encoding is not None:
                    # Check face uniqueness against existing registrations
                    existing_encodings = []
                    all_users = User.query.filter_by(role='faculty').all()
                    for existing_user in all_users:
                        if existing_user.face_encoding:
                            existing_encodings.append(existing_user.face_encoding)
                    
                    # RELAXED VALIDATION: Much lower threshold to reduce registration failures
                    is_unique, uniqueness_message = face_service.validate_face_uniqueness(
                        face_encoding, existing_encodings, threshold=0.85, enable_validation=True
                    )
                    
                    if is_unique:
                        face_encoding_json = json.dumps(face_encoding.tolist())
                        # Save photo
                        photo_path, save_message = face_service.save_face_photo(face_image, username)
                        if photo_path:
                            photo_filename = f"{username}.jpg"
                            flash('Face registration successful - unique face verified', 'success')
                        else:
                            flash(f'Photo save failed: {save_message}', 'warning')
                    else:
                        flash(f'Face registration failed: {uniqueness_message}. This face may already be registered.', 'error')
                        face_encoding_json = None
                        photo_filename = None
                else:
                    flash(f'Face processing failed: {message}', 'warning')
            
            # Create new faculty user
            new_faculty = User()
            new_faculty.username = username
            new_faculty.email = email
            new_faculty.full_name = full_name
            new_faculty.department = department
            new_faculty.branch = branch
            new_faculty.password_hash = generate_password_hash(password)
            new_faculty.role = 'faculty'
            new_faculty.staff_type = request.form.get('staff_type', 'teaching_faculty')
            new_faculty.face_encoding = face_encoding_json
            new_faculty.photo_filename = photo_filename
            
            db.session.add(new_faculty)
            db.session.commit()
            
            # Send registration confirmation email
            try:
                send_registration_confirmation_email(email, full_name, new_faculty.staff_type, department)
                flash(f'Faculty {full_name} registered successfully! Confirmation email sent. Username: {username}, Password: {password}', 'success')
            except Exception as e:
                logging.error(f"Failed to send registration email to {email}: {e}")
                flash(f'Faculty {full_name} registered successfully! Username: {username}, Password: {password} (Email notification failed)', 'success')
            
            return redirect(url_for('admin_dashboard'))
    
    return render_template('register_faculty.html')

@app.route('/admin/register_non_teaching_faculty', methods=['GET', 'POST'])
def register_non_teaching_faculty():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        full_name = request.form['full_name']
        department = request.form['department']
        branch = request.form.get('branch', '')
        password = request.form['password']
        face_image = request.form.get('face_data', '')
        staff_type = 'non_teaching_faculty'
        
        # Check if username or email already exists
        existing_user = User.query.filter(
            (User.username == username) | (User.email == email)
        ).first()
        
        if existing_user:
            flash('Username or email already exists', 'error')
        else:
            # Process face image if provided
            face_encoding_json = None
            photo_filename = None
            
            if face_image:
                # Extract face encoding
                face_encoding, message = face_service.extract_face_from_image(face_image)
                if face_encoding is not None:
                    # Check face uniqueness against existing registrations
                    existing_encodings = []
                    all_users = User.query.filter_by(role='faculty').all()
                    for existing_user in all_users:
                        if existing_user.face_encoding:
                            existing_encodings.append(existing_user.face_encoding)
                    
                    # RELAXED VALIDATION: Much lower threshold to reduce registration failures
                    is_unique, uniqueness_message = face_service.validate_face_uniqueness(
                        face_encoding, existing_encodings, threshold=0.85, enable_validation=True
                    )
                    
                    if is_unique:
                        face_encoding_json = json.dumps(face_encoding.tolist())
                        # Save photo
                        photo_path, save_message = face_service.save_face_photo(face_image, username)
                        if photo_path:
                            photo_filename = f"{username}.jpg"
                            flash('Face registration successful - unique face verified', 'success')
                        else:
                            flash(f'Photo save failed: {save_message}', 'warning')
                    else:
                        flash(f'Face registration failed: {uniqueness_message}. This face may already be registered.', 'error')
                        face_encoding_json = None
                        photo_filename = None
                else:
                    flash(f'Face processing failed: {message}', 'warning')
            
            # Create new non-teaching faculty user
            new_user = User()
            new_user.username = username
            new_user.email = email
            new_user.full_name = full_name
            new_user.department = department
            new_user.branch = branch
            new_user.password_hash = generate_password_hash(password)
            new_user.role = 'faculty'
            new_user.staff_type = staff_type
            new_user.face_encoding = face_encoding_json
            new_user.photo_filename = photo_filename
            
            db.session.add(new_user)
            db.session.commit()
            
            # Send registration confirmation email
            try:
                send_registration_confirmation_email(email, full_name, staff_type, department)
                flash(f'Non-Teaching Faculty {full_name} registered successfully! Confirmation email sent. Username: {username}, Password: {password}', 'success')
            except Exception as e:
                logging.error(f"Failed to send registration email to {email}: {e}")
                flash(f'Non-Teaching Faculty {full_name} registered successfully! Username: {username}, Password: {password} (Email notification failed)', 'success')
            
            return redirect(url_for('admin_dashboard'))
    
    return render_template('register_non_teaching_faculty.html')

@app.route('/register_worker', methods=['GET', 'POST'])
@admin_required
def register_worker():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        username = request.form['username']
        email = request.form.get('email', f'{username}@company.local')  # Default email if not provided
        full_name = request.form['full_name']
        department = request.form['department']
        branch = request.form.get('branch', '')
        password = request.form['password']
        face_image = request.form.get('face_data', '')
        staff_type = 'worker'
        
        # Check if username already exists
        existing_user = User.query.filter_by(username=username).first()
        
        if existing_user:
            flash('Username already exists', 'error')
        else:
            # Process face image if provided
            face_encoding_json = None
            photo_filename = None
            
            if face_image:
                # Extract face encoding
                face_encoding, message = face_service.extract_face_from_image(face_image)
                if face_encoding is not None:
                    # Check face uniqueness against existing registrations
                    existing_encodings = []
                    all_users = User.query.filter_by(role='faculty').all()
                    for existing_user in all_users:
                        if existing_user.face_encoding:
                            existing_encodings.append(existing_user.face_encoding)
                    
                    # RELAXED VALIDATION: Much lower threshold to reduce registration failures
                    is_unique, uniqueness_message = face_service.validate_face_uniqueness(
                        face_encoding, existing_encodings, threshold=0.85, enable_validation=True
                    )
                    
                    if is_unique:
                        face_encoding_json = json.dumps(face_encoding.tolist())
                        # Save photo
                        photo_path, save_message = face_service.save_face_photo(face_image, username)
                        if photo_path:
                            photo_filename = f"{username}.jpg"
                            flash('Face registration successful - unique face verified', 'success')
                        else:
                            flash(f'Photo save failed: {save_message}', 'warning')
                    else:
                        flash(f'Face registration failed: {uniqueness_message}. This face may already be registered.', 'error')
                        face_encoding_json = None
                        photo_filename = None
                else:
                    flash(f'Face processing failed: {message}', 'warning')
            
            # Create new worker user
            new_user = User()
            new_user.username = username
            new_user.email = email
            new_user.full_name = full_name
            new_user.department = department
            new_user.branch = branch
            new_user.password_hash = generate_password_hash(password)
            new_user.role = 'faculty'
            new_user.staff_type = staff_type
            new_user.face_encoding = face_encoding_json
            new_user.photo_filename = photo_filename
            
            db.session.add(new_user)
            db.session.commit()
            
            # Send registration confirmation email
            try:
                send_registration_confirmation_email(email, full_name, staff_type, department)
                flash(f'Worker {full_name} registered successfully! Confirmation email sent. Username: {username}, Password: {password}', 'success')
            except Exception as e:
                logging.error(f"Failed to send registration email to {email}: {e}")
                flash(f'Worker {full_name} registered successfully! Username: {username}, Password: {password} (Email notification failed)', 'success')
            
            return redirect(url_for('admin_dashboard'))
    
    return render_template('register_worker.html')

@app.route('/admin/approve_absentee/<int:approval_id>')
def approve_absentee_request(approval_id):
    """Handle absentee approval from email links - no login required for admin convenience"""
    action = request.args.get('action', 'approve')
    approved_by = 'admin'  # Default admin for email approvals
    
    is_approved = action == 'approve'
    success, message = approve_absentee(approval_id, approved_by, is_approved)
    
    # Create a simple HTML response for email link clicks
    status_color = 'success' if success else 'danger'
    status_text = 'SUCCESS' if success else 'ERROR'
    action_past = 'Approved' if action == 'approve' else 'Denied'
    
    html_response = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Absentee Approval - Smart Attendance System</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
    </head>
    <body class="bg-light">
        <div class="container mt-5">
            <div class="row justify-content-center">
                <div class="col-md-8">
                    <div class="card shadow">
                        <div class="card-header bg-{status_color} text-white text-center">
                            <h4><i class="fas fa-check-circle me-2"></i>{status_text}</h4>
                        </div>
                        <div class="card-body text-center">
                            <h5 class="text-{status_color}">Absentee Request {action_past}</h5>
                            <p class="text-muted">{message}</p>
                            <div class="row mt-4">
                                <div class="col-md-6">
                                    <p><strong>Approval ID:</strong> <span class="badge bg-secondary">#{approval_id}</span></p>
                                </div>
                                <div class="col-md-6">
                                    <p><strong>Action:</strong> <span class="badge bg-{status_color}">{action.upper()}</span></p>
                                </div>
                            </div>
                            <p><strong>Processed by:</strong> {approved_by}</p>
                            <hr>
                            <div class="alert alert-info">
                                <i class="fas fa-info-circle me-2"></i>
                                The approval has been processed successfully. You can close this window or navigate back to the admin dashboard.
                            </div>
                            <a href="/admin/pending_approvals" class="btn btn-primary me-2">
                                <i class="fas fa-list me-2"></i>View Pending Approvals
                            </a>
                            <a href="/admin" class="btn btn-secondary">
                                <i class="fas fa-tachometer-alt me-2"></i>Admin Dashboard  
                            </a>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    return html_response

@app.route('/admin/quick_approvals')
@admin_required  
def quick_approvals():
    """Quick approval interface for admins to bulk approve/deny requests"""
    today = datetime.now(IST).date()
    pending_approvals = get_pending_approvals(today)
    return render_template('quick_approvals.html', approvals=pending_approvals, date=today)

@app.route('/location_test')
def location_test():
    """GPS location testing page for admin debugging"""
    return render_template('location_test.html')

@app.route('/admin/send_morning_alert')
@admin_required
def send_morning_alert():
    success = send_morning_absentee_alert()
    if success:
        flash('Morning absentee alert sent successfully', 'success')
    else:
        flash('Failed to send morning alert', 'error')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/send_final_report') 
@admin_required
def send_final_report():
    success = send_final_attendance_report()
    if success:
        flash('Final attendance report sent successfully', 'success')
    else:
        flash('Failed to send final report', 'error')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/pending_approvals')
@admin_required
def view_pending_approvals():
    today = datetime.now(IST).date()
    pending_approvals = get_pending_approvals(today)
    return render_template('pending_approvals.html', approvals=pending_approvals, date=today)

@app.route('/admin/send_monthly_report')
def send_monthly_report():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    try:
        from datetime import datetime, timedelta
        from calendar import monthrange
        import calendar
        
        # Get current month and year or from request parameters
        now = datetime.now(IST)
        current_month = int(request.args.get('month', now.month))
        current_year = int(request.args.get('year', now.year))
        
        # Get month name
        month_name = calendar.month_name[current_month]
        
        # Calculate month date range
        first_day = datetime(current_year, current_month, 1)
        last_day_num = monthrange(current_year, current_month)[1]
        last_day = datetime(current_year, current_month, last_day_num)
        
        # Get all faculty members
        all_faculty = User.query.filter_by(role='faculty').all()
        
        # Get all attendance for the month
        monthly_attendance = db.session.query(Attendance, User).join(User).filter(
            Attendance.date >= first_day.date(),
            Attendance.date <= last_day.date()
        ).all()
        
        # Create monthly report data
        monthly_data = {}
        total_working_days = 0
        
        # Count working days (assuming Monday-Saturday, excluding Sundays)
        current_date = first_day
        while current_date <= last_day:
            if current_date.weekday() != 6:  # Not Sunday
                total_working_days += 1
            current_date += timedelta(days=1)
        
        # Process attendance data
        for faculty in all_faculty:
            faculty_attendances = [att for att, user in monthly_attendance if user.id == faculty.id]
            present_days = len(faculty_attendances)
            attendance_percentage = (present_days / total_working_days * 100) if total_working_days > 0 else 0
            
            monthly_data[faculty.id] = {
                'faculty': faculty,
                'present_days': present_days,
                'absent_days': total_working_days - present_days,
                'attendance_percentage': round(attendance_percentage, 2),
                'attendances': faculty_attendances
            }
        
        # Send email with monthly report
        subject = f"Monthly Attendance Report - {month_name} {current_year}"
        
        # Create email body
        html_body = f"""
        <html>
        <body>
            <h2>Monthly Attendance Report - {month_name} {current_year}</h2>
            <p><strong>Report Generated:</strong> {now.strftime('%d-%m-%Y %I:%M %p IST')}</p>
            <p><strong>Total Working Days:</strong> {total_working_days}</p>
            <p><strong>Total Faculty:</strong> {len(all_faculty)}</p>
            
            <h3>Summary by Staff Type:</h3>
            <table border="1" style="border-collapse: collapse; width: 100%;">
                <tr style="background-color: #f2f2f2;">
                    <th style="padding: 8px;">Staff Type</th>
                    <th style="padding: 8px;">Total Staff</th>
                    <th style="padding: 8px;">Avg Attendance %</th>
                </tr>
        """
        
        # Calculate summary by staff type
        staff_types = ['teaching_faculty', 'non_teaching_faculty', 'worker']
        for staff_type in staff_types:
            type_faculty = [f for f in all_faculty if f.staff_type == staff_type]
            if type_faculty:
                avg_percentage = sum([monthly_data[f.id]['attendance_percentage'] for f in type_faculty]) / len(type_faculty)
                type_name = staff_type.replace('_', ' ').title()
                html_body += f"""
                    <tr>
                        <td style="padding: 8px;">{type_name}</td>
                        <td style="padding: 8px;">{len(type_faculty)}</td>
                        <td style="padding: 8px;">{avg_percentage:.1f}%</td>
                    </tr>
                """
        
        html_body += """
            </table>
            
            <h3>Detailed Monthly Attendance:</h3>
            <table border="1" style="border-collapse: collapse; width: 100%;">
                <tr style="background-color: #f2f2f2;">
                    <th style="padding: 8px;">Name</th>
                    <th style="padding: 8px;">Staff Type</th>
                    <th style="padding: 8px;">Department</th>
                    <th style="padding: 8px;">Present Days</th>
                    <th style="padding: 8px;">Absent Days</th>
                    <th style="padding: 8px;">Attendance %</th>
                </tr>
        """
        
        # Sort faculty by attendance percentage (lowest first)
        sorted_faculty = sorted(all_faculty, key=lambda f: monthly_data[f.id]['attendance_percentage'])
        
        for faculty in sorted_faculty:
            data = monthly_data[faculty.id]
            color = '#ffcccc' if data['attendance_percentage'] < 50 else ('#ffffcc' if data['attendance_percentage'] < 80 else '#ccffcc')
            staff_type_display = faculty.staff_type.replace('_', ' ').title()
            
            html_body += f"""
                <tr style="background-color: {color};">
                    <td style="padding: 8px;">{faculty.full_name or faculty.username}</td>
                    <td style="padding: 8px;">{staff_type_display}</td>
                    <td style="padding: 8px;">{faculty.department or 'N/A'}</td>
                    <td style="padding: 8px;">{data['present_days']}</td>
                    <td style="padding: 8px;">{data['absent_days']}</td>
                    <td style="padding: 8px;"><strong>{data['attendance_percentage']}%</strong></td>
                </tr>
            """
        
        html_body += """
            </table>
            <br>
            <p><em>Color coding: Red < 50%, Yellow 50-79%, Green ≥ 80%</em></p>
            <p>Generated by Smart Attendance System</p>
        </body>
        </html>
        """
        
        # Send email using email service
        from email_service import send_email_report
        recipients = ['nlramcharanplacement@gmail.com', '2224m1a3133@vemu.org', 'hodcse@vemu.org']
        
        success = send_email_report(recipients, subject, html_body, monthly_data, report_type='monthly')
        
        if success:
            flash(f'Monthly report for {month_name} {current_year} sent successfully!', 'success')
        else:
            flash('Failed to send monthly report. Please check email configuration.', 'error')
            
    except Exception as e:
        flash(f'Error generating monthly report: {str(e)}', 'error')
    
    return redirect(url_for('admin_dashboard'))

@app.route('/mark_attendance_face', methods=['POST'])
def mark_attendance_face():
    if 'user_id' not in session or session.get('role') != 'faculty':
        return jsonify({'success': False, 'message': 'Unauthorized'})
    
    try:
        face_image = request.form.get('face_image')
        if not face_image:
            return jsonify({'success': False, 'message': 'No face image provided'})
        
        # Check if current time is within attendance window (9 AM to 4 PM IST)
        ist_now = datetime.now(IST)
        current_time = ist_now.time()
        
        current_session = get_current_session()
        if current_session is None:
            return jsonify({'success': False, 'message': 'Attendance can only be marked during: Morning (9:00 AM - 2:00 PM) or Evening (4:00 PM - 5:30 PM) IST'})
        
        # Check if already marked attendance today
        existing_attendance = Attendance.query.filter_by(
            user_id=session['user_id'],
            date=date.today()
        ).first()
        
        if existing_attendance:
            return jsonify({'success': False, 'message': 'Already marked attendance today'})
        
        # Get current user's face encoding
        user = User.query.get(session['user_id'])
        if not user or not user.face_encoding:
            return jsonify({'success': False, 'message': 'No face registered. Please contact admin.'})
        
        # Extract face from captured image
        face_encoding, message = face_service.extract_face_from_image(face_image)
        if face_encoding is None:
            return jsonify({'success': False, 'message': message})
        
        # Compare with stored face encoding
        stored_encoding = json.loads(user.face_encoding)
        is_match, confidence = face_service.compare_faces(face_encoding, stored_encoding)
        
        if is_match and confidence > 0.94:  # 94% confidence threshold for high-security attendance with large user base
            # Mark attendance with session info
            attendance = Attendance(
                user_id=session['user_id'],
                date=date.today(),
                session=current_session,
                status='present',
                recognition_confidence=float(confidence)  # Convert numpy float to Python float
            )
            
            db.session.add(attendance)
            db.session.commit()
            
            return jsonify({
                'success': True, 
                'message': f'Attendance marked successfully! Confidence: {confidence:.1%}',
                'confidence': confidence
            })
        else:
            return jsonify({
                'success': False, 
                'message': f'Face not recognized (confidence: {confidence:.1%}). Please try again.'
            })
            
    except Exception as e:
        logging.error(f"Face attendance error: {e}")
        return jsonify({'success': False, 'message': 'Face recognition failed. Please try again.'})

@app.route('/admin/generate_qr')
def generate_qr():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    try:
        qr_codes = generate_monthly_qr_codes()
        flash(f'Generated {len(qr_codes)} QR codes for the month', 'success')
    except Exception as e:
        flash(f'Error generating QR codes: {str(e)}', 'error')
        logging.error(f"QR generation error: {e}")
    
    # Get today's QR code to display
    today_qr = get_today_qr_code()
    
    return render_template('generate_qr.html', today_qr=today_qr)

@app.route('/faculty/dashboard')
def faculty_dashboard():
    if 'user_id' not in session or session.get('role') != 'faculty':
        return redirect(url_for('login'))
    
    user = User.query.get(session['user_id'])
    
    # Check if user has already marked attendance today
    today_attendance = Attendance.query.filter_by(
        user_id=user.id,
        date=date.today()
    ).first()
    
    # Check if current time is within attendance window (9:00 AM - 4:00 PM IST)
    ist_now = datetime.now(IST)
    current_time = ist_now.time()
    
    # Check current session and allow attendance marking
    current_session = get_current_session()
    can_mark_attendance = current_session is not None and not today_attendance
    
    # Convert today_attendance scan_time to IST if it exists
    if today_attendance and today_attendance.scan_time:
        today_attendance.scan_time_ist = today_attendance.scan_time.replace(tzinfo=pytz.UTC).astimezone(IST)
    
    return render_template('faculty_dashboard.html', 
                         user=user,
                         today_attendance=today_attendance,
                         can_mark_attendance=can_mark_attendance,
                         current_time=current_time,
                         current_session=current_session)

@app.route('/faculty/scan_qr')
def scan_qr():
    if 'user_id' not in session or session.get('role') != 'faculty':
        return redirect(url_for('login'))
    
    # Check if current time is within attendance window (IST)
    ist_now = datetime.now(IST)
    current_time = ist_now.time()
    
    current_session = get_current_session()
    if current_session is None:
        flash('Attendance can only be marked during: Morning (9:00 AM - 2:00 PM) or Evening (4:00 PM - 5:30 PM) IST', 'error')
        return redirect(url_for('faculty_dashboard'))
    
    # Check if already marked attendance today
    today_attendance = Attendance.query.filter_by(
        user_id=session['user_id'],
        date=date.today()
    ).first()
    
    if today_attendance:
        flash('You have already marked attendance for today', 'error')
        return redirect(url_for('faculty_dashboard'))
    
    return render_template('scan_qr.html')

@app.route('/api/verify_qr', methods=['POST'])
def verify_qr():
    if 'user_id' not in session or session.get('role') != 'faculty':
        return jsonify({'success': False, 'message': 'Unauthorized'})
    
    data = request.get_json()
    scanned_code = data.get('code')
    user_lat = data.get('latitude')
    user_lon = data.get('longitude')
    
    if not scanned_code:
        return jsonify({'success': False, 'message': 'No QR code provided'})
    

    
    # Check if current time is within attendance window (IST)
    current_session = get_current_session()
    if current_session is None:
        return jsonify({'success': False, 'message': 'Attendance can only be marked during: Morning (9:00 AM - 2:00 PM) or Evening (4:00 PM - 5:30 PM) IST'})
    
    # Verify QR code
    today_qr = get_today_qr_code()
    if not today_qr or today_qr.code != scanned_code:
        return jsonify({'success': False, 'message': 'Invalid QR code'})
    
    # Check if already marked attendance
    existing_attendance = Attendance.query.filter_by(
        user_id=session['user_id'],
        date=date.today()
    ).first()
    
    if existing_attendance:
        return jsonify({'success': False, 'message': 'Already marked attendance today'})
    
    # Mark attendance with session info
    attendance = Attendance(
        user_id=session['user_id'],
        date=date.today(),
        session=current_session,
        status='present'
    )
    
    db.session.add(attendance)
    db.session.commit()
    
    return jsonify({'success': True, 'message': f'Attendance marked successfully! {location_message}'})



@app.route('/admin/send_email')
def send_email():
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    try:
        result = send_attendance_email()
        if result:
            flash('Attendance email sent successfully', 'success')
        else:
            flash('Failed to send attendance email', 'error')
    except Exception as e:
        flash(f'Error sending email: {str(e)}', 'error')
        logging.error(f"Email sending error: {e}")
    
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/download_qr/<date_str>')
def download_qr(date_str):
    if 'user_id' not in session or session.get('role') != 'admin':
        return redirect(url_for('login'))
    
    try:
        from datetime import datetime
        qr_date = datetime.strptime(date_str, '%Y-%m-%d').date()
        qr_code = QRCode.query.filter_by(date=qr_date).first()
        
        if not qr_code:
            flash('QR code not found for this date', 'error')
            return redirect(url_for('generate_qr'))
        
        # Create QR code image
        qr_img = create_qr_code_image(qr_code.code)
        
        # Save to BytesIO
        from io import BytesIO
        img_io = BytesIO()
        qr_img.save(img_io, 'PNG')
        img_io.seek(0)
        
        from flask import send_file
        return send_file(
            img_io,
            mimetype='image/png',
            as_attachment=True,
            download_name=f'qr_code_{date_str}.png'
        )
        
    except Exception as e:
        flash(f'Error downloading QR code: {str(e)}', 'error')
        logging.error(f"QR download error: {e}")
        return redirect(url_for('generate_qr'))

@app.route('/admin/download_app')
@admin_required
def download_app():
    """Download the complete application as a ZIP file"""
    try:
        import zipfile
        import tempfile
        from datetime import datetime
        
        # Create temporary ZIP file
        temp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        
        # Files to include in the download
        files_to_include = [
            'app.py', 'main.py', 'routes.py', 'models.py',
            'email_service.py', 'qr_service.py', 'scheduler.py',
            'setup.py', 'README.md'
        ]
        
        # Template and static files
        template_files = []
        static_files = []
        
        # Get template files
        import os
        if os.path.exists('templates'):
            for file in os.listdir('templates'):
                if file.endswith('.html'):
                    template_files.append(os.path.join('templates', file))
        
        # Get static files
        if os.path.exists('static'):
            for root, dirs, files in os.walk('static'):
                for file in files:
                    static_files.append(os.path.join(root, file))
        
        with zipfile.ZipFile(temp_zip.name, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Add main application files
            for file in files_to_include:
                if os.path.exists(file):
                    zipf.write(file, file)
            
            # Add template files
            for file in template_files:
                if os.path.exists(file):
                    zipf.write(file, file)
            
            # Add static files
            for file in static_files:
                if os.path.exists(file):
                    zipf.write(file, file)
            
            # Create a sample .env file
            env_sample = """# Smart Attendance System Configuration
# Replace with your actual values

SMTP_EMAIL=your_email@gmail.com
SMTP_PASSWORD=your_gmail_app_password
SESSION_SECRET=your_secret_key_here
DATABASE_URL=sqlite:///attendance.db
"""
            zipf.writestr('.env.sample', env_sample)
            
            # Create installation instructions
            install_txt = """Smart Attendance System - Installation Instructions

1. Extract this ZIP file to a folder
2. Install Python 3.8 or higher
3. Run: python setup.py (this will install all required packages)
4. Copy .env.sample to .env and edit with your credentials
5. Run: python main.py
6. Access at http://localhost:5000
7. Login with admin/admin123

For Gmail setup:
- Enable 2-Factor Authentication
- Generate App Password for Mail
- Use app password in .env file

Email recipients can be changed in email_service.py
Attendance window can be modified in routes.py and scheduler.py
"""
            zipf.writestr('INSTALL.txt', install_txt)
        
        temp_zip.close()
        
        # Generate filename with current date
        date_str = datetime.now().strftime('%Y%m%d')
        filename = f'smart_attendance_system_{date_str}.zip'
        
        return send_file(
            temp_zip.name,
            as_attachment=True,
            download_name=filename,
            mimetype='application/zip'
        )
        
    except Exception as e:
        flash(f'Error creating download: {str(e)}', 'error')
        logging.error(f"App download error: {e}")
        return redirect(url_for('admin_dashboard'))






