from scripts.evaluate_swebench_docker import classify_infrastructure_failure


def test_astropy_build_corruption_is_an_infrastructure_failure() -> None:
    output = """
    Getting requirements to build editable did not run successfully
    ModuleNotFoundError: No module named 'setuptools.dep_util'
    ImportError while loading conftest
    astropy.logger.LoggingError
    >>>>> Test Exit Code: 4
    """

    assert classify_infrastructure_failure(output, 0) is not None


def test_normal_test_failure_is_not_an_infrastructure_failure() -> None:
    output = "1 failed, 24 passed\n>>>>> Test Exit Code: 1"

    assert classify_infrastructure_failure(output, 0) is None


def test_container_failure_before_test_reporting_is_infrastructure() -> None:
    assert classify_infrastructure_failure("docker: daemon unavailable", 125) is not None
