#
# This source file is part of the TimeCAP open-source project
#
# SPDX-FileCopyrightText: 2026 Schmiedmayer Lab, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
#
# SPDX-License-Identifier: MIT
#
"""The extractors used to caption WESAD sessions."""
from __future__ import annotations

from annotator import Annotator
from extractors import ChannelConfig
from extractors.cross_channel import CrossChannelExtractor
from extractors.semantic import SemanticExtractor
from extractors.statistical import StatisticalExtractor
from extractors.structural import StructuralExtractor
from synthesizers.wesad_states import default_wesad_synthesizers


def build_annotator(config: ChannelConfig) -> Annotator:
    """Statistical, structural, semantic and WESAD state captions."""
    return Annotator([
        StatisticalExtractor(config),
        StructuralExtractor(config),
        SemanticExtractor(config),
        CrossChannelExtractor(
            config,
            synthesizers=default_wesad_synthesizers(),
        ),
    ])
