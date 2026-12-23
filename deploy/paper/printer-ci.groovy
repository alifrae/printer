// Source of the `printer-ci` Jenkins job: every check upstream's CI runs, then the
// deployment image and a confinement smoke test, all for one exact commit.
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
export PATH="$WORKSPACE/uvenv/bin:$PATH" PYTEST_ADDOPTS="--junitxml=$WORKSPACE/junit.xml"
mkdir -p "$HOME"
cd src
n=0
until uv sync --all-extras --locked -q; do n=$((n+1)); test $n -lt 5; sleep 20; done
uv run s check all --ci
'''
      }
    }
    stage('Image') {
      steps {
        sh '''#!/bin/bash
set -euo pipefail
export HOME="$WORKSPACE/home" UV_CACHE_DIR="$WORKSPACE/../printer-uv-cache"
export PATH="$WORKSPACE/uvenv/bin:$PATH"
image="printer-paper:${COMMIT_SHA:0:7}"
df -h "$WORKSPACE"
docker build --build-arg BUILD_SHA="$COMMIT_SHA" -t "$image" src
cd src
uv run s docker smoke --image "$image"
docker image inspect --format 'image={{.Id}} size={{.Size}}' "$image"
'''
      }
    }
  }
  post {
    always { junit testResults: 'junit.xml', allowEmptyResults: true }
    cleanup { deleteDir() }
  }
}
