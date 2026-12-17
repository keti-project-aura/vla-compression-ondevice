#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Import shim: the drifting loss moved to `lerobot.policies.drifting_util`.

It started life here but is now shared by PI05 and XVLA as well, and those
policies must not import the MolmoAct2 package (this module's package __init__
pulls in the full model). Kept so existing imports keep working.
"""

from lerobot.policies.drifting_util import (  # noqa: F401
    drift_loss,
    drift_loss_grouped,
    validate_temperatures,
)
