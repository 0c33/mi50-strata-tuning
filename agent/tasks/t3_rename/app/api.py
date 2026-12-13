from app import db
from app.service import display_name


def handle(path):
    """GET /users/<id> -> {"id": .., "name": ..}; anything else -> 404."""
    parts = path.strip("/").split("/")
    if len(parts) == 2 and parts[0] == "users" and parts[1].isdigit():
        user = db.get_usr(int(parts[1]))
        if user:
            return 200, {"id": user["id"], "name": display_name(user["id"])}
    return 404, {"error": "not found"}
