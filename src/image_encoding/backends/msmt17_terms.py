"""
Terms of MSMT17, the person re-identification dataset, as they bear on weights trained on it.

Its release agreement (http://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf, archived 2022-05-20) says that the
dataset "will be used for the purpose of scientific researches only", "will not be used for any commercial purpose in
any form" and "will not be further distributed". It does not mention trained models, so each of these is unspecified for
the weights, as ``license_kit.DatasetTerms`` treats the terms of other datasets, and a use policy refuses it unless it
accepts unspecified uses.
"""

from license_kit import LicenseDefinition, LicenseTerms, Permission

MSMT17_TERMS: LicenseDefinition = LicenseDefinition(
    title="MSMT17 release agreement, as it bears on weights trained on MSMT17",
    short_title="MSMT17 terms",
    identifier="LicenseRef-MSMT17-Terms",
    url="http://www.pkuvmc.com/agreement/RELEASE_AGREEMENT-MSMT17.pdf",
    terms=LicenseTerms(
        commercial_use=Permission.UNSPECIFIED,
        non_research_use=Permission.UNSPECIFIED,
        ai_training=Permission.ALLOWED,
        modification=Permission.ALLOWED,
        redistribution=Permission.UNSPECIFIED,
        modified_redistribution=Permission.UNSPECIFIED,
        network_service=Permission.ALLOWED,
        attribution=None,
        modification_notice=None,
        source_disclosure=None,
        downstream_terms=None,
        share_alike=None,
    ),
)
