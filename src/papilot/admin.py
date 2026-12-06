"""Admin CLI - for whoever has direct access to the machine (or container) with the database.

There is no open registration: users exist because an admin made them. This tool needs no
login: being able to run it means you can already read and write ``storage/auth.sqlite3``,
which is the highest authority there is. It does what an admin can do in the web page
(add, disable, set a password) - and still works when every admin password is lost.

In Docker:  docker compose exec papilot python -m papilot.admin list-users

python -m papilot.admin add-user alice            # prompts for the password
python -m papilot.admin add-user bob --role admin
python -m papilot.admin list-users
python -m papilot.admin disable-user alice
python -m papilot.admin set-password admin        # forgotten password: set a new one
python -m papilot.admin create-key alice --name laptop
"""

from __future__ import annotations

import argparse
import getpass
import sys

from papilot import auth


def main() -> int:
    parser = argparse.ArgumentParser(prog="papilot.admin", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add-user", help="create a user")
    add.add_argument("username")
    add.add_argument("--role", choices=["user", "admin"], default="user")
    add.add_argument("--password", help="omit to be prompted (recommended)")

    sub.add_parser("list-users", help="show all users")

    for name, text in (("disable-user", "block a user"), ("enable-user", "unblock a user")):
        sub.add_parser(name, help=text).add_argument("username")

    reset = sub.add_parser("set-password", help="set a new password (e.g. a forgotten one)")
    reset.add_argument("username")
    reset.add_argument("--password", help="omit to be prompted (recommended)")

    key = sub.add_parser("create-key", help="mint an API key for a user (shown once)")
    key.add_argument("username")
    key.add_argument("--name", default="cli")

    args = parser.parse_args()
    auth.init_db()
    try:
        if args.command == "add-user":
            password = args.password or getpass.getpass("Password (min 8 chars): ")
            if not args.password and password != getpass.getpass("Repeat password: "):
                print("passwords do not match")
                return 1
            user = auth.create_user(args.username, password, args.role)
            print(f"created {user.role} '{user.username}' (id {user.id})")
        elif args.command == "list-users":
            for u in auth.list_users():
                print(f"{u.id:3d}  {u.username:20s} {u.role:6s} {'DISABLED' if u.disabled else ''}")
        elif args.command in ("disable-user", "enable-user"):
            found = auth.set_disabled(args.username, args.command == "disable-user")
            print("ok" if found else "no such user")
            return 0 if found else 1
        elif args.command == "set-password":
            password = args.password or getpass.getpass("New password (min 8 chars): ")
            if not args.password and password != getpass.getpass("Repeat password: "):
                print("passwords do not match")
                return 1
            auth.update_user(args.username, password=password)
            print(f"password of '{args.username}' changed - sign in with the new one")
        elif args.command == "create-key":
            user = next((u for u in auth.list_users() if u.username == args.username), None)
            if user is None:
                print("no such user")
                return 1
            created = auth.create_api_key(user.id, args.name)
            print(f"API key (shown once, store it now): {created['key']}")
    except (ValueError, LookupError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
