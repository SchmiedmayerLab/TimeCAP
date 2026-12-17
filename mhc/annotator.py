#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""The extractors used to caption MHC data, daily and weekly."""
from __future__ import annotations

from annotator import Annotator
from extractors import ChannelConfig
from extractors.semantic import SemanticExtractor
from extractors.structural import StructuralExtractor
from mhc.cross_channel import default_extractor


def build_annotator(config: ChannelConfig) -> Annotator:
    """Structural, semantic and cross-channel captions for an MHC channel config."""
    return Annotator([
        StructuralExtractor(config),
        SemanticExtractor(config),
        default_extractor(config),
    ])
