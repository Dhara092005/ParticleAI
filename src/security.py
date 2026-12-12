"""Local account/role controls, expiring scoped tokens and failed-login throttling."""

import hashlib
import hmac
import re
import secrets
import time

from src.control_store import audit, now, transaction
from src.utils import ROOT
from src.hosting import public_readonly

PERMISSIONS = {
    "viewer": {"read", "predict"},
    "scientist": {"read", "predict", "train", "study", "protocol"},
    "admin": {"read", "predict", "train", "study", "protocol", "manage"},
}


def configured(root=ROOT):
    with transaction(root) as connection:
        return connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def current_principal(name=None, root=ROOT):
    if public_readonly():
        return {"name": "public_visitor", "role": "viewer", "mode": "public_readonly"}
    with transaction(root) as connection:
        rows = connection.execute("SELECT name,role,enabled FROM users").fetchall()
    if not rows:
        return {"name": "local_owner", "role": "admin", "mode": "local_owner_setup"}
    for row in rows:
        if row["name"] == name and row["enabled"]:
            return {"name": row["name"], "role": row["role"], "mode": "authenticated"}
    return None


def require(principal, permission):
    if public_readonly() and permission not in {"read", "predict"}:
        raise PermissionError("This action is owner-only and is disabled on the public host.")
    if principal is None or permission not in PERMISSIONS.get(principal.get("role"), set()):
        raise PermissionError(f"This action requires {permission} permission.")


def create_user(name, password, role, principal=None, root=ROOT):
    if public_readonly():
        raise PermissionError("Account creation is disabled on the public host.")
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]{3,48}", name)
        or not 12 <= len(password) <= 128
        or role not in PERMISSIONS
    ):
        raise ValueError(
            "Use a 3–48 character account name, 12–128 character password and valid role."
        )
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600000).hex()
    with transaction(root) as connection:
        first = connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is None
        if first:
            if role != "admin":
                raise ValueError("The initial account must be an administrator.")
        else:
            if principal and principal.get("mode") == "local_owner_setup":
                raise PermissionError("Accounts are now configured; sign in as an administrator.")
            require(principal, "manage")
        connection.execute(
            "INSERT INTO users(name,salt,password_hash,role) VALUES(?,?,?,?)",
            (name, salt, digest, role),
        )
        audit(
            connection,
            principal["name"] if principal else "setup",
            "account_created",
            {"account": name, "role": role},
        )


def authenticate(name, password, root=ROOT):
    with transaction(root) as connection:
        row = connection.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
        salt = bytes.fromhex(row["salt"]) if row else b"unknown-account!"
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600000).hex()
        success = (
            row
            and row["enabled"]
            and row["locked_until"] <= time.time()
            and hmac.compare_digest(digest, row["password_hash"])
        )
        if not success:
            if row:
                failures = row["failures"] + 1
                connection.execute(
                    "UPDATE users SET failures=?,locked_until=? WHERE name=?",
                    (failures, time.time() + 600 if failures >= 5 else row["locked_until"], name),
                )
            audit(connection, name[:48], "login_failed", {})
        else:
            connection.execute("UPDATE users SET failures=0,locked_until=0 WHERE name=?", (name,))
            audit(connection, name, "login_succeeded", {})
    return current_principal(name, root) if success else None


def issue_token(owner, days, principal, root=ROOT):
    require(principal, "manage")
    if not isinstance(days, int) or not 1 <= days <= 90:
        raise ValueError("Token lifetime must be 1–90 days.")
    token = secrets.token_urlsafe(32)
    token_id = secrets.token_hex(8)
    with transaction(root) as connection:
        user = connection.execute("SELECT enabled FROM users WHERE name=?", (owner,)).fetchone()
        if not user or not user["enabled"]:
            raise ValueError("Token owner must be an enabled account.")
        connection.execute(
            "INSERT INTO tokens VALUES(?,?,?,?,?,0)",
            (
                token_id,
                hashlib.sha256(token.encode()).hexdigest(),
                owner,
                now(),
                time.time() + days * 86400,
            ),
        )
        audit(
            connection,
            principal["name"],
            "api_token_issued",
            {"token_id": token_id, "owner": owner, "days": days},
        )
    return token_id, token


def token_principal(token, root=ROOT):
    digest = hashlib.sha256(token.encode()).hexdigest()
    with transaction(root) as connection:
        row = connection.execute(
            "SELECT u.name,u.role FROM tokens t JOIN users u ON u.name=t.owner WHERE t.digest=? AND t.revoked=0 AND t.expires>? AND u.enabled=1",
            (digest, time.time()),
        ).fetchone()
    return dict(row) if row else None


def revoke_token(token_id, principal, root=ROOT):
    require(principal, "manage")
    with transaction(root) as connection:
        connection.execute("UPDATE tokens SET revoked=1 WHERE id=?", (token_id,))
        audit(connection, principal["name"], "api_token_revoked", {"token_id": token_id})


def change_access(name, role, enabled, principal, root=ROOT):
    require(principal, "manage")
    if role not in PERMISSIONS:
        raise ValueError("Unknown role.")
    with transaction(root) as connection:
        row = connection.execute("SELECT * FROM users WHERE name=?", (name,)).fetchone()
        if not row:
            raise ValueError("Unknown account.")
        admins = connection.execute(
            "SELECT COUNT(*) FROM users WHERE role='admin' AND enabled=1"
        ).fetchone()[0]
        if (
            row["role"] == "admin"
            and row["enabled"]
            and admins == 1
            and (role != "admin" or not enabled)
        ):
            raise ValueError("Keep at least one enabled administrator.")
        connection.execute(
            "UPDATE users SET role=?,enabled=? WHERE name=?", (role, int(enabled), name)
        )
        audit(
            connection,
            principal["name"],
            "account_access_changed",
            {"account": name, "role": role, "enabled": bool(enabled)},
        )


def login_gate():
    import streamlit as st

    if (
        st.session_state.get("account_name")
        and time.time() - st.session_state.get("login_time", 0) > 8 * 3600
    ):
        st.session_state.clear()
    principal = current_principal(st.session_state.get("account_name"))
    if principal and principal["mode"] == "public_readonly":
        st.sidebar.caption("Public viewer access · original research dashboard")
        return principal
    if principal and principal["mode"] == "local_owner_setup":
        st.sidebar.caption("Local owner mode · accounts not configured")
        return principal
    if principal:
        st.sidebar.caption(f"Signed in: {principal['name']} · {principal['role']}")
        if st.sidebar.button("Sign out"):
            st.session_state.clear()
            st.rerun()
        return principal
    st.title("Sign in to ParticleAI")
    with st.form("account_login"):
        name = st.text_input("Account name")
        password = st.text_input("Password", type="password", max_chars=128)
        if st.form_submit_button("Sign in"):
            if authenticate(name, password):
                st.session_state["account_name"] = name
                st.session_state["login_time"] = time.time()
                st.rerun()
            st.error("Sign-in failed or account temporarily locked.")
    st.stop()
