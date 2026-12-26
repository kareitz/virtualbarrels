"""Open an LSEG Workspace desktop session.

Workspace must be running and signed in on this Mac. The app key is read from
the macOS Keychain (service "lseg-app-key") at run time and is never printed
or saved.
"""
import subprocess

import lseg.data as ld


def _app_key():
    r = subprocess.run(
        ["security", "find-generic-password", "-s", "lseg-app-key", "-w"],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError("No app key in the Keychain under 'lseg-app-key'.")
    return r.stdout.strip()


def open_session():
    session = ld.session.desktop.Definition(app_key=_app_key()).get_session()
    session.open()
    if session.open_state != ld.OpenState.Opened:
        raise RuntimeError(f"Workspace session did not open: {session.open_state}")
    ld.session.set_default(session)
    return session
