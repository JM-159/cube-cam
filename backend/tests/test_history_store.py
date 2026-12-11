"""The solve history in Supabase (cubecam/history.py), against a stand-in for Supabase's REST API."""

import json
import sqlite3
import urllib.parse

import pytest

from cubecam import history

ANALYSIS = {"summary": {"time": 12.5, "moves": 50, "tps": 4.0, "rotations": 2, "score": 6.0, "timed": True},
            "pauses": [{"gap": 0.5}],
            "phases": [{"title": "Cross", "key": "cross", "time": 2.0, "move_count": 7, "pause_time": 0.5}]}


class FakeSupabase:
    def __init__(self):
        self.rows, self.next_id, self.online = {}, 100, True

    def __call__(self, cfg, method, path, body=None, prefer=None):
        if not self.online:
            raise OSError("offline")
        table, _, query = path.partition("?")
        assert table == "solves"
        q = dict(urllib.parse.parse_qsl(query))
        if method == "POST":
            row = dict(body, id=self.next_id)
            self.next_id += 1
            self.rows[row["id"]] = json.loads(json.dumps(row))
            return [row] if prefer == "return=representation" else None
        if method == "GET":
            out = [r for r in self.rows.values()
                   if all(str(r[k]) == v[3:] for k, v in q.items() if k not in ("select", "order"))]
            return [{"id": r["id"]} for r in out] if q.get("select") == "id" else sorted(out, key=lambda r: r["id"])
        if method == "DELETE":
            gone = self.rows.pop(int(q["id"][3:]), None)
            return [gone] if gone else []
        raise AssertionError(method)


@pytest.fixture
def remote(tmp_path, monkeypatch):
    fake = FakeSupabase()
    monkeypatch.setattr(history, "DB", str(tmp_path / "history.db"))
    monkeypatch.setattr(history, "_remote", lambda: ("https://example.invalid", "sb_secret_test"))
    monkeypatch.setattr(history, "_call", fake)
    return fake


def save(n=1):
    return history.save(f"R U R' {n}", "R@0.0 U@0.5", None, "typed", ANALYSIS)


def test_saves_go_to_supabase_and_list_from_it(remote):
    s = save()
    assert s["id"] == 100 and list(remote.rows) == [100]
    assert remote.rows[100]["splits"][0]["key"] == "cross"
    assert [x["id"] for x in history.list_all()] == [100]
    assert history.get(100)["solution"] == "R@0.0 U@0.5"


def test_offline_save_is_sent_later_once(remote):
    remote.online = False
    s = save()
    assert remote.rows == {} and [x["id"] for x in history.list_all()] == [s["id"]]  # the local copy shows offline
    remote.online = True
    listed = history.list_all()
    assert len(remote.rows) == 1 and len(listed) == 1
    assert listed[0]["id"] == next(iter(remote.rows))  # the local copy now has Supabase's number
    history.list_all()
    assert len(remote.rows) == 1  # not sent twice


def test_old_local_file_is_sent_without_doubling(remote):
    con = sqlite3.connect(history.DB)
    con.execute("create table solves (id integer primary key autoincrement, created_at text not null, source text not null,"
                " scramble text not null, solution text not null, total_time real, time real, moves integer, tps real,"
                " rotations integer, pause_time real, pauses integer, score real, splits text not null)")
    for i in range(2):
        con.execute("insert into solves (created_at, source, scramble, solution, splits) values (?,?,?,?,?)",
                    (f"2026-11-26T05:28:4{i}+00:00", "video", f"F {i}", "R@0.0", "[]"))
    con.commit()
    con.close()
    # one of them was copied to Supabase already (as the 5 real solves were)
    remote.rows[6] = {"id": 6, "created_at": "2026-11-26T05:28:40+00:00", "source": "video", "scramble": "F 0",
                      "solution": "R@0.0", "total_time": None, "time": None, "moves": None, "tps": None, "rotations": None,
                      "pause_time": None, "pauses": None, "score": None, "splits": []}
    listed = history.list_all()
    assert len(remote.rows) == 2 and len(listed) == 2
    assert sorted(r["scramble"] for r in remote.rows.values()) == ["F 0", "F 1"]


def test_delete_needs_supabase(remote):
    s = save()
    remote.online = False
    with pytest.raises(history.StoreError):
        history.delete(s["id"])
    assert history.get(s["id"]) is not None
    remote.online = True
    assert history.delete(s["id"])
    assert remote.rows == {} and history.list_all() == []


def test_without_the_secret_key_it_stays_local(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB", str(tmp_path / "history.db"))
    assert history._remote() is None and history.where() == "local"
    s = save()
    assert [x["id"] for x in history.list_all()] == [s["id"]]
    assert history.delete(s["id"]) and history.list_all() == []
