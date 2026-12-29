# -*- coding: utf-8 -*-
# Added for the reproduction (not part of the authors' code).
# The preprocessing scripts read the raw GPS tables from a MySQL server that is not provided.
# connect(args) returns a MySQL connection as before (default), or, with --db-backend sqlite
# --sqlite-file F, an SQLite connection that behaves the same way for the queries the scripts use:
# cursor().execute(sql), fetchall(), rows as tuples or (dict_cursor=True) as dicts, GPS_TIME as datetime.
import datetime
import sqlite3


class _Cursor:
    def __init__(self, conn, dict_rows):
        self._c = conn.cursor()
        self._dict = dict_rows

    def execute(self, sql, params=()):
        self._c.execute(sql, params)
        return self

    def fetchall(self):
        cols = [d[0] for d in self._c.description]
        out = []
        for row in self._c.fetchall():
            row = list(row)
            for i, c in enumerate(cols):
                if c == 'GPS_TIME' and isinstance(row[i], str):
                    row[i] = datetime.datetime.strptime(row[i], '%Y-%m-%d %H:%M:%S')
            out.append(dict(zip(cols, row)) if self._dict else tuple(row))
        return out

    def close(self):
        self._c.close()


class _SqliteConn:
    def __init__(self, path, dict_rows):
        self._conn = sqlite3.connect(path)
        self._dict = dict_rows

    def cursor(self):
        return _Cursor(self._conn, self._dict)

    def close(self):
        self._conn.close()


def connect(args, dict_cursor=False):
    if getattr(args, 'db_backend', 'mysql') == 'sqlite':
        return _SqliteConn(args.sqlite_file, dict_cursor)
    import pymysql
    kw = dict(host=args.host, port=args.port, user=args.usr, password=args.passwd, db=args.db)
    if dict_cursor:
        kw['cursorclass'] = pymysql.cursors.DictCursor
    return pymysql.connect(**kw)
