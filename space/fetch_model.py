#!/usr/bin/env python3
"""Docker로 띄울 때 시작 전에 모델을 받아 온다. 내용은 pill_serving.model_fetch에 있다."""

import sys

from pill_serving.model_fetch import main

if __name__ == "__main__":
    sys.exit(main())
