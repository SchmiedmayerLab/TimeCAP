#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""Optional TimeNet integration: caption a TimeNet dataset and write the captions back as a child dataset.

TimeCap runs without TimeNet. The modules here import ``timenet`` only inside
the functions that need it; install it with
``pip install -r integrations/timenet/requirements.txt``.
"""
