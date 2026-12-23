#!/bin/bash
# The artifact's own MySQL server, set up as in dseal-eval (Makefile db-start): native brew mysqld 9.7, data in
# code/.mysql/, 127.0.0.1:3308 (dseal-eval uses 3307), no password, binary collation, supervised by launchd.
# usage: tools/db.sh start | stop | reset
root="$(cd "$(dirname "$0")/.." && pwd)"; MY="$root/.mysql"; LABEL=dseal-artifact.mysqld; PORT=3308
BIN="$(brew --prefix mysql@9.7 2>/dev/null || echo /opt/homebrew/opt/mysql@9.7)/bin"
case "$1" in
  start)
    mkdir -p "$MY"
    [ -f "$MY/my.cnf" ] || printf "[mysqld]\ndatadir=$MY/data\nsocket=$MY/mysql.sock\npid-file=$MY/mysqld.pid\nlog-error=$MY/mysqld.err\nport=$PORT\nbind-address=127.0.0.1\nmysqlx=OFF\ncharacter-set-server=utf8mb4\ncollation-server=utf8mb4_0900_bin\ninnodb_buffer_pool_size=1G\ninnodb_redo_log_capacity=1G\n" > "$MY/my.cnf"
    [ -d "$MY/data" ] || "$BIN/mysqld" --defaults-file="$MY/my.cnf" --initialize-insecure
    launchctl list $LABEL >/dev/null 2>&1 || launchctl submit -l $LABEL -- "$BIN/mysqld" --defaults-file="$MY/my.cnf"
    for i in $(seq 60); do nc -z 127.0.0.1 $PORT 2>/dev/null && break; sleep 1; done
    nc -z 127.0.0.1 $PORT && echo "MySQL on 127.0.0.1:$PORT (data in .mysql/, supervised by launchd)" || { echo "MySQL did not start; see $MY/mysqld.err"; exit 1; } ;;
  stop)  launchctl list $LABEL >/dev/null 2>&1 && launchctl remove $LABEL && echo stopped || echo "not running" ;;
  reset) "$0" stop; rm -rf "$MY/data"; echo "data removed (reload with experiments/e0b_mysql_load.py)" ;;
  *) echo "usage: $0 start|stop|reset"; exit 2 ;;
esac
