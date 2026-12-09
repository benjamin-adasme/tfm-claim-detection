from tfm_claim_detection.cli import COMMANDS, build_parser


def test_cli_parser_maps_command_to_script():
    parser = build_parser()
    namespace = parser.parse_args(["run", "--limit", "2"])

    assert namespace.command == "run"
    assert namespace.args == ["--limit", "2"]


def test_cli_commands_reference_existing_scripts():
    from tfm_claim_detection.cli import SCRIPTS_DIR

    for script_name in COMMANDS.values():
        assert (SCRIPTS_DIR / script_name).exists()
