"""
auth_ui.py
──────────
Streamlit UI for Login, Sign-Up and Forgot-Password screens.
Keeps all auth-page rendering separate from the main app.
"""

import streamlit as st
from firebase_auth import send_password_reset, sign_in, sign_up


# ── Auth page router ──────────────────────────────────────────────────────────

def render_auth_page() -> None:
    """
    Top-level auth renderer. Shows login, signup or reset-password page
    based on st.session_state.auth_page.
    Returns nothing; sets st.session_state.user on successful auth.
    """
    # Initialise which sub-page to show
    if "auth_page" not in st.session_state:
        st.session_state.auth_page = "login"

    st.markdown(
        """
        <style>
        .auth-container { max-width: 420px; margin: 60px auto; }
        .auth-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
        .auth-subtitle { color: #888; margin-bottom: 1.5rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    page = st.session_state.auth_page

    if page == "login":
        _render_login()
    elif page == "signup":
        _render_signup()
    elif page == "reset":
        _render_reset_password()


# ── Login ─────────────────────────────────────────────────────────────────────

def _render_login() -> None:
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    st.markdown('<p class="auth-title">📚 DocChat</p>', unsafe_allow_html=True)
    st.markdown('<p class="auth-subtitle">Sign in to access your RAG assistant</p>', unsafe_allow_html=True)

    with st.form("login_form", clear_on_submit=False):
        email    = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password", placeholder="••••••••")
        submitted = st.form_submit_button("Sign In", use_container_width=True)

        if submitted:
            email    = email.strip()
            password = password.strip()

            # ── Validation ────────────────────────────────────────────────────
            if not email or not password:
                st.error("Please fill in all fields.")
                return

            # ── Firebase sign-in ──────────────────────────────────────────────
            try:
                with st.spinner("Signing in…"):
                    user_info = sign_in(email, password)
                st.session_state.user = user_info
                st.session_state.auth_page = "login"   # reset for next logout
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Create an account", use_container_width=True):
            st.session_state.auth_page = "signup"
            st.rerun()
    with col2:
        if st.button("Forgot password?", use_container_width=True):
            st.session_state.auth_page = "reset"
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ── Sign-up ───────────────────────────────────────────────────────────────────

def _render_signup() -> None:
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    st.markdown('<p class="auth-title">📚 DocChat</p>', unsafe_allow_html=True)
    st.markdown('<p class="auth-subtitle">Create a new account</p>', unsafe_allow_html=True)

    with st.form("signup_form", clear_on_submit=False):
        display_name     = st.text_input("Display Name", placeholder="Jane Doe")
        email            = st.text_input("Email", placeholder="you@example.com")
        password         = st.text_input("Password", type="password", placeholder="Min. 6 characters")
        confirm_password = st.text_input("Confirm Password", type="password", placeholder="Repeat password")
        submitted = st.form_submit_button("Create Account", use_container_width=True)

        if submitted:
            email            = email.strip()
            password         = password.strip()
            confirm_password = confirm_password.strip()
            display_name     = display_name.strip()

            # ── Validation ────────────────────────────────────────────────────
            if not email or not password or not confirm_password:
                st.error("Please fill in all required fields.")
                return
            if len(password) < 6:
                st.error("Password must be at least 6 characters.")
                return
            if password != confirm_password:
                st.error("Passwords do not match.")
                return

            # ── Firebase sign-up ──────────────────────────────────────────────
            try:
                with st.spinner("Creating your account…"):
                    user_info = sign_up(email, password, display_name)
                st.success("✅ Account created! Signing you in…")
                st.session_state.user = user_info
                st.session_state.auth_page = "login"
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if st.button("← Back to Sign In", use_container_width=True):
        st.session_state.auth_page = "login"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ── Forgot password ───────────────────────────────────────────────────────────

def _render_reset_password() -> None:
    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    st.markdown('<p class="auth-title">🔑 Reset Password</p>', unsafe_allow_html=True)
    st.markdown('<p class="auth-subtitle">Enter your email to receive a reset link</p>', unsafe_allow_html=True)

    with st.form("reset_form", clear_on_submit=True):
        email     = st.text_input("Email", placeholder="you@example.com")
        submitted = st.form_submit_button("Send Reset Email", use_container_width=True)

        if submitted:
            email = email.strip()
            if not email:
                st.error("Please enter your email address.")
                return
            try:
                with st.spinner("Sending reset email…"):
                    send_password_reset(email)
                st.success("✅ Password reset email sent. Check your inbox.")
            except ValueError as exc:
                st.error(str(exc))

    if st.button("← Back to Sign In", use_container_width=True):
        st.session_state.auth_page = "login"
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
