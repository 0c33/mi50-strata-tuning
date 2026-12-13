import app.db as db
from app.api import handle
from app.service import directory


def test_new_name_exists_and_old_is_gone():
    assert db.get_user(1)["name"] == "ada"
    assert not hasattr(db, "get_usr")


def test_api():
    assert handle("/users/2") == (200, {"id": 2, "name": "Linus"})
    assert handle("/users/9")[0] == 404


def test_directory():
    assert directory() == ["Ada", "Linus"]
