from gaiastreams import archive


class Unauthorized(Exception):
    code = 401


def test_retry_logs_in_again_after_401(monkeypatch):
    logins = []
    monkeypatch.setattr(archive, "_logged_in", True)
    monkeypatch.setattr(archive.time, "sleep", lambda s: None)
    monkeypatch.setattr(archive, "login", lambda force=False: logins.append(force))
    calls = iter([Unauthorized("HTTP Error 401"), "ok"])

    def fn():
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    assert archive.retry(fn, tries=3) == "ok"
    assert logins == [True]


def test_retry_does_not_relogin_on_other_errors(monkeypatch):
    logins = []
    monkeypatch.setattr(archive, "_logged_in", True)
    monkeypatch.setattr(archive.time, "sleep", lambda s: None)
    monkeypatch.setattr(archive, "login", lambda force=False: logins.append(force))
    calls = iter([ConnectionError("reset"), "ok"])

    def fn():
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    assert archive.retry(fn, tries=3) == "ok"
    assert logins == []
