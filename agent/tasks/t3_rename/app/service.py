from app.db import get_usr, all_ids


def display_name(user_id):
    user = get_usr(user_id)
    return user["name"].title() if user else "<unknown>"


def directory():
    return [display_name(i) for i in all_ids()]
