// Source of the `printer-ci` Jenkins job: every check for one exact commit.
pipeline {
  agent { label 'vps-linux' }
  options {
    skipDefaultCheckout()
    disableConcurrentBuilds()
    timeout(time: 90, unit: 'MINUTES')
    buildDiscarder(logRotator(numToKeepStr: '10'))
  }
  environment {
    UV_HTTP_TIMEOUT = '300'
    UV_CONCURRENT_DOWNLOADS = '3'
  }
  stages {
    stage('Checkout') {
      steps {
        deleteDir()
        sh '''#!/bin/bash
set -euo pipefail
echo "$COMMIT_SHA" | grep -Eqx '[0-9a-f]{40}'
python3 -m venv uvenv
uvenv/bin/pip install -q 'uv==0.13.*'
git init -q src
git -C src fetch -q --depth 1 https://github.com/alifrae/printer.git "$COMMIT_SHA"
git -C src checkout -q --detach FETCH_HEAD
test "$(git -C src rev-parse HEAD)" = "$COMMIT_SHA"
'''
      }
    }
    stage('Checks') {
      steps {
        sh '''#!/bin/bash
set -euo pipefail
export HOME="$WORKSPACE/home" UV_CACHE_DIR="$WORKSPACE/../printer-uv-cache"
export PATH="$WORKSPACE/uvenv/bin:$PATH"
mkdir -p "$HOME"
cd src
n=0
until uv sync --all-extras --locked -q; do n=$((n+1)); test $n -lt 5; sleep 20; done
for step in format lint typecheck codegen; do uv run s check "$step" --ci; done
# Jenkins runs steps with SIGINT ignored, which the terminal tests' Ctrl-C needs.
sigint() {
  python3 -c 'import os,signal,sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}
PYTEST_ADDOPTS="--junitxml=$WORKSPACE/junit.xml" sigint uv run s check test --ci
uv run s check build --ci
'''
      }
    }
  }
  post {
    always { junit testResults: 'junit.xml', allowEmptyResults: true }
    cleanup { deleteDir() }
  }
}
