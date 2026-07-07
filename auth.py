"""
auth.py — Simple credentials-based authentication for Streamlit.

Reads username/password from ``.streamlit/secrets.toml`` (``[auth]`` section).
If the secrets file is missing or ``[auth]`` is not configured, auth is
silently disabled so the app works offline / during development.

Usage in app.py::

    from auth import require_auth
    require_auth()   # <-- call before any other Streamlit code
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Optional, Tuple

import streamlit as st

from config import settings

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
AUTH_COOKIE_NAME = "df_auth"


def _load_credentials() -> Optional[Tuple[str, str]]:
    """
    Return (username, password) from secrets, or None if auth is not
    configured.
    """
    try:
        auth = st.secrets.get("auth")
        if auth is None:
            return None

        username = auth.get("username")
        password = auth.get("password")
        password_hash = auth.get("password_hash")

        if not username:
            return None
        if password_hash:
            return (username, password_hash)  # stored as SHA-256 hex
        if password:
            return (username, password)

        return None
    except Exception:
        return None


def _hash_password(password: str) -> str:
    """Return SHA-256 hex digest."""
    return hashlib.sha256(password.encode()).hexdigest()


def _verify_password(plain: str, stored: str, is_hash: bool = False) -> bool:
    """Verify a plain-text password against a stored (plain or hash) value."""
    if is_hash:
        return _hash_password(plain) == stored
    return plain == stored


def require_auth() -> None:
    """
    Call at the top of app.py to gate all content behind a login form.

    If auth is not configured in secrets, this is a no-op (the app runs
    without authentication).
    """
    creds = _load_credentials()
    if creds is None:
        # Auth not configured — silently allow access
        logger.info("Auth not configured — running without authentication")
        return

    username, stored_password = creds
    # Detect if stored value is a hash
    is_hash = len(stored_password) == 64 and all(c in "0123456789abcdef" for c in stored_password.lower())

    # ── Initialise session state ────────────────────────────────────
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "auth_user" not in st.session_state:
        st.session_state.auth_user = ""

    # ── Already authenticated ───────────────────────────────────────
    if st.session_state.authenticated:
        # Show logout in sidebar
        with st.sidebar:
            st.markdown(f"👤 **{st.session_state.auth_user}**")
            if st.button("🚪 Logout", type="secondary", use_container_width=True):
                st.session_state.authenticated = False
                st.session_state.auth_user = ""
                st.rerun()
        return

    # ── Show login form ─────────────────────────────────────────────
    st.markdown("""
    <style>
    .login-container {
        max-width: 400px; margin: 80px auto; padding: 40px;
        background: #161b22; border-radius: 12px; border: 1px solid #30363d;
        text-align: center;
    }
    .login-container h1 { color: #58a6ff; }
    .login-container p { color: #8b949e; }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("<div class='login-container'>", unsafe_allow_html=True)
    st.image("https://img.icons8.com/nolan/128/security-shield.png", width=100)
    st.markdown("<h1>DeepGuard AI</h1>", unsafe_allow_html=True)
    st.markdown("<p>Sign in to continue</p>", unsafe_allow_html=True)

    with st.form("login_form"):
        inp_user = st.text_input("Username", placeholder="admin")
        inp_pass = st.text_input("Password", type="password", placeholder="••••••••")
        submitted = st.form_submit_button("🔐 Sign In", type="primary", use_container_width=True)

        if submitted:
            if inp_user == username and _verify_password(inp_pass, stored_password, is_hash):
                st.session_state.authenticated = True
                st.session_state.auth_user = inp_user
                logger.info("Successful login: %s", inp_user)
                st.rerun()
            else:
                st.error("❌ Invalid username or password.")

    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()  # <-- everything after this line is gated


def is_authenticated() -> bool:
    """Check current auth status without rendering the login form."""
    return st.session_state.get("authenticated", False)
