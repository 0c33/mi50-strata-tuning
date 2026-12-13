"""In-memory user store."""

_USERS = {1: {"id": 1, "name": "ada"}, 2: {"id": 2, "name": "linus"}}


def get_usr(user_id):
    """Return the user dict for user_id, or None."""
    return _USERS.get(user_id)


def all_ids():
    return sorted(_USERS)
