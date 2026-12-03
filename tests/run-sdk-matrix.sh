#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
fixture_dir=$(mktemp -d)
ready="$fixture_dir/addr"
fixture_pid=

cleanup() {
    touch "$ready.stop"
    if [ -n "$fixture_pid" ]; then
        wait "$fixture_pid" || cat "$fixture_dir/fixture.log"
    fi
    rm -f "$ready" "$ready.stop" "$fixture_dir/fixture.test" "$fixture_dir/fixture.log"
    rmdir "$fixture_dir"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

go test -c -o "$fixture_dir/fixture.test" .
SDK_FIXTURE_READY_FILE="$ready" "$fixture_dir/fixture.test" -test.run '^TestLocalSDKFixture$' > "$fixture_dir/fixture.log" 2>&1 &
fixture_pid=$!
attempt=0
while [ ! -s "$ready" ]; do
    if ! kill -0 "$fixture_pid" 2>/dev/null || [ "$attempt" -ge 60 ]; then
        cat "$fixture_dir/fixture.log"
        exit 1
    fi
    sleep 0.2
    attempt=$((attempt + 1))
done

"${PYTHON:-python3}" tests/sdk_matrix.py "$(cat "$ready")"
