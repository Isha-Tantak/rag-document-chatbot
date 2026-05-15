"""
firebase_auth.py
────────────────
Handles all Firebase Authentication operations via the REST API.
Uses Firebase Auth REST API so no Admin SDK is required on the client side.

Required environment variables (add to .env):
    FIREBASE_API_KEY          — your Firebase Web API Key
    FIREBASE_PROJECT_ID       — your Firebase project ID (optional, for display)
"""

import os
import re
import time
import requests
from dotenv import load_dotenv

load_dotenv()

FIREBASE_API_KEY = os.getenv("FIREBASE_API_KEY")

# ── Firebase Auth REST endpoints ──────────────────────────────────────────────
_BASE_URL = "https://identitytoolkit.googleapis.com/v1/accounts"

SIGN_UP_URL    = f"{_BASE_URL}:signUp?key={FIREBASE_API_KEY}"
SIGN_IN_URL    = f"{_BASE_URL}:signInWithPassword?key={FIREBASE_API_KEY}"
REFRESH_URL    = f"https://securetoken.googleapis.com/v1/token?key={FIREBASE_API_KEY}"
GET_USER_URL   = f"{_BASE_URL}:lookup?key={FIREBASE_API_KEY}"
RESET_PWD_URL  = f"{_BASE_URL}:sendOobCode?key={FIREBASE_API_KEY}"


# ── Input validation helpers ──────────────────────────────────────────────────

# RFC-5322-inspired regex — catches the most common malformed addresses
_EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)

_DISPOSABLE_DOMAINS = {
    # common throwaway / spam domains
    "mailinator.com", "guerrillamail.com", "trashmail.com",
    "tempmail.com", "throwam.com", "yopmail.com", "sharklasers.com",
    "guerrillamailblock.com", "grr.la", "guerrillamail.info",
    "spam4.me", "maildrop.cc", "dispostable.com",
}


def validate_email(email: str) -> None:
    """
    Validate an email address before sending it to Firebase.
    Raises ValueError with a descriptive message if invalid.

    Checks performed:
    - Not empty
    - No leading / trailing whitespace (catches copy-paste mistakes)
    - Basic RFC-5322 structure  (local@domain.tld)
    - Local part length ≤ 64 chars  (RFC-5321)
    - Total length ≤ 254 chars      (RFC-5321)
    - Domain has at least one dot
    - TLD is at least 2 characters
    - No consecutive dots
    - Not a known disposable / throwaway domain
    """
    if not email:
        raise ValueError("Email address cannot be empty.")

    if email != email.strip():
        raise ValueError("Email address must not contain leading or trailing spaces.")

    if len(email) > 254:
        raise ValueError("Email address is too long (max 254 characters).")

    if not _EMAIL_REGEX.match(email):
        raise ValueError("Invalid email address format. Please enter a valid email (e.g. user@example.com).")

    local, domain = email.rsplit("@", 1)

    if len(local) > 64:
        raise ValueError("The part before '@' is too long (max 64 characters).")

    if ".." in email:
        raise ValueError("Email address must not contain consecutive dots.")

    if domain.lower() in _DISPOSABLE_DOMAINS:
        raise ValueError("Disposable / temporary email addresses are not allowed.")


def validate_password(password: str) -> None:
    """
    Validate a password before sending it to Firebase.
    Raises ValueError with a descriptive message if invalid.

    Checks performed:
    - Not empty
    - Minimum 6 characters (Firebase minimum)
    - Maximum 128 characters (sane upper bound)
    - At least one letter  (prevents purely numeric passwords)
    - At least one digit or special character
    - No leading / trailing whitespace
    """
    if not password:
        raise ValueError("Password cannot be empty.")

    if password != password.strip():
        raise ValueError("Password must not start or end with a space.")

    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    if len(password) > 128:
        raise ValueError("Password is too long (max 128 characters).")

    if not re.search(r"[a-zA-Z]", password):
        raise ValueError("Password must contain at least one letter.")

    if not re.search(r"[0-9!@#$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?`~]", password):
        raise ValueError("Password must contain at least one digit or special character.")


def validate_display_name(name: str) -> None:
    """
    Validate a display name.
    Raises ValueError if invalid.
    """
    if not name:
        raise ValueError("Display name cannot be empty.")

    if len(name.strip()) < 2:
        raise ValueError("Display name must be at least 2 characters long.")

    if len(name) > 50:
        raise ValueError("Display name is too long (max 50 characters).")

    if not re.match(r"^[a-zA-Z0-9 '_\-\.]+$", name):
        raise ValueError("Display name may only contain letters, numbers, spaces, and . _ - ' characters.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_firebase_error(response: requests.Response) -> str:
    """Extract a human-readable error message from a Firebase error response."""
    try:
        error_code = response.json()["error"]["message"]
    except Exception:
        return "An unknown error occurred. Please try again."

    messages = {
        "EMAIL_EXISTS":                  "This email is already registered. Please log in.",
        "INVALID_EMAIL":                 "Invalid email address.",
        "WEAK_PASSWORD : Password should be at least 6 characters":
                                         "Password must be at least 6 characters.",
        "WEAK_PASSWORD":                 "Password is too weak. Use at least 6 characters.",
        "EMAIL_NOT_FOUND":               "No account found with this email.",
        "INVALID_PASSWORD":              "Incorrect password. Please try again.",
        "INVALID_LOGIN_CREDENTIALS":     "Incorrect email or password. Please try again.",
        "USER_DISABLED":                 "This account has been disabled.",
        "TOO_MANY_ATTEMPTS_TRY_LATER":   "Too many failed attempts. Please try again later.",
        "TOKEN_EXPIRED":                 "Your session has expired. Please log in again.",
        "USER_NOT_FOUND":                "No account found with this email.",
        "MISSING_PASSWORD":              "Please enter a password.",
        "MISSING_EMAIL":                 "Please enter an email address.",
    }
    return messages.get(error_code, f"Error: {error_code}")


# ── Core auth functions ───────────────────────────────────────────────────────

def sign_up(email: str, password: str, display_name: str = "") -> dict:
    """
    Register a new user with email + password.
    Returns a dict with keys: uid, email, idToken, refreshToken, expiresIn
    Raises ValueError on failure.
    """
    # ── Local validation before hitting Firebase ──────────────────────────────
    validate_email(email)
    validate_password(password)
    if display_name:
        validate_display_name(display_name)

    payload = {
        "email": email,
        "password": password,
        "returnSecureToken": True,
    }
    resp = requests.post(SIGN_UP_URL, json=payload, timeout=10)
    if not resp.ok:
        raise ValueError(_parse_firebase_error(resp))

    data = resp.json()
    return {
        "uid":          data["localId"],
        "email":        data["email"],
        "display_name": display_name or email.split("@")[0],
        "idToken":      data["idToken"],
        "refreshToken": data["refreshToken"],
        "expiresAt":    time.time() + int(data["expiresIn"]),
    }


def sign_in(email: str, password: str) -> dict:
    """
    Sign in an existing user.
    Returns same shape as sign_up().
    Raises ValueError on failure.
    """
    # ── Local validation before hitting Firebase ──────────────────────────────
    validate_email(email)
    if not password:
        raise ValueError("Password cannot be empty.")

    payload = {
        "email": email,
        "password": password,
        "returnSecureToken": True,
    }
    resp = requests.post(SIGN_IN_URL, json=payload, timeout=10)
    if not resp.ok:
        raise ValueError(_parse_firebase_error(resp))

    data = resp.json()
    return {
        "uid":          data["localId"],
        "email":        data["email"],
        "display_name": data.get("displayName") or data["email"].split("@")[0],
        "idToken":      data["idToken"],
        "refreshToken": data["refreshToken"],
        "expiresAt":    time.time() + int(data["expiresIn"]),
    }


def refresh_token(refresh_token_str: str) -> dict:
    """
    Exchange a refresh token for a new idToken.
    Returns updated token info dict (uid, idToken, refreshToken, expiresAt).
    Raises ValueError on failure.
    """
    payload = {
        "grant_type":    "refresh_token",
        "refresh_token": refresh_token_str,
    }
    resp = requests.post(REFRESH_URL, json=payload, timeout=10)
    if not resp.ok:
        raise ValueError(_parse_firebase_error(resp))

    data = resp.json()
    return {
        "uid":          data["user_id"],
        "idToken":      data["id_token"],
        "refreshToken": data["refresh_token"],
        "expiresAt":    time.time() + int(data["expires_in"]),
    }


def send_password_reset(email: str) -> None:
    """Send a password-reset email. Raises ValueError on failure."""
    validate_email(email)
    payload = {"requestType": "PASSWORD_RESET", "email": email}
    resp = requests.post(RESET_PWD_URL, json=payload, timeout=10)
    if not resp.ok:
        raise ValueError(_parse_firebase_error(resp))


# ── Session token management ──────────────────────────────────────────────────

def is_token_expired(user_info: dict) -> bool:
    """Return True if the stored idToken has expired (with 60-s buffer)."""
    return time.time() >= user_info.get("expiresAt", 0) - 60


def ensure_valid_token(user_info: dict) -> dict:
    """
    If the idToken is expired, refresh it automatically.
    Returns (possibly updated) user_info dict.
    Raises ValueError if refresh fails.
    """
    if is_token_expired(user_info):
        refreshed = refresh_token(user_info["refreshToken"])
        user_info.update(refreshed)
    return user_info
