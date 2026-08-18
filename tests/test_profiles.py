from workchestra.agents.profiles import builtin_profiles


def test_builtin_profiles_require_evidence_before_missing_claims() -> None:
    profiles = builtin_profiles()

    for profile in profiles.list():
        assert "verify the absence" in profile.system_prompt
        assert "unverified gap" in profile.system_prompt
    assert "find_tests or search" in profiles.get("coding").system_prompt
