#!/usr/bin/env python3
"""
Real-World Scenario Tests for Agent Builder Phase 2

This file contains 20+ realistic agent building scenarios to ensure
the Phase 2 system works correctly in practical situations.

Scenarios include:
- Different agent types (analysis, execution, research, coordination, monitoring)
- Various complexity levels (simple to complex)
- Edge cases (ambiguous, vague, contradictory requirements)
- Domain-specific agents (code, data, security, DevOps, etc.)
"""

import pytest
from ai-ml.agent_builder import build_agent_from_requirements, AgentType


class TestCodeDomainScenarios:
    """Scenarios for code analysis and generation agents."""

    def test_python_code_analyzer(self):
        """Scenario: Python code quality analyzer."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that analyzes Python code for quality metrics, "
                "detects anti-patterns, checks PEP 8 compliance, identifies "
                "performance bottlenecks, and suggests refactoring opportunities"
            ),
            agent_name="python-analyzer",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success
        assert output.profile.type == AgentType.ANALYSIS
        assert "Python" in output.profile.metadata.get("purpose", "")

    def test_test_generator_agent(self):
        """Scenario: Automated test case generator."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that generates unit tests from source code, "
                "covers edge cases and boundary conditions, identifies untested "
                "paths, and maintains test quality metrics"
            ),
            agent_name="test-generator",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success
        assert output.profile.type == AgentType.EXECUTION

    def test_code_refactorer(self):
        """Scenario: Code refactoring advisor."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that suggests code refactorings, applies design "
                "patterns, improves readability, reduces complexity, and maintains "
                "backward compatibility"
            ),
            agent_name="code-refactorer",
        )
        assert output.success

    def test_api_documentation_generator(self):
        """Scenario: API documentation generator."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that generates API documentation from source code, "
                "keeps docs synchronized, generates OpenAPI specs, creates usage "
                "examples, and maintains changelog"
            ),
            agent_name="api-doc-gen",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success

    def test_git_analyzer(self):
        """Scenario: Git history analyzer."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that analyzes git commit history, identifies code "
                "patterns, tracks metrics over time, finds regressions, and suggests "
                "architectural improvements"
            ),
            agent_name="git-analyzer",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success


class TestDataPipelineScenarios:
    """Scenarios for data processing and pipeline agents."""

    def test_etl_orchestrator(self):
        """Scenario: ETL pipeline orchestrator."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that orchestrates complex ETL pipelines, monitors "
                "data quality, handles errors gracefully, coordinates between sources "
                "and destinations, and maintains data lineage"
            ),
            agent_name="etl-orchestrator",
            agent_type=AgentType.COORDINATION,
        )
        assert output.success
        assert output.profile.type == AgentType.COORDINATION

    def test_data_quality_monitor(self):
        """Scenario: Data quality monitoring agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that monitors data quality metrics, detects anomalies, "
                "validates against schemas, triggers alerts, and maintains quality reports"
            ),
            agent_name="data-quality-monitor",
            agent_type=AgentType.MONITORING,
        )
        assert output.success
        assert output.profile.type == AgentType.MONITORING

    def test_data_migration_agent(self):
        """Scenario: Database migration agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that manages database migrations, validates schema "
                "changes, handles rollbacks, maintains backward compatibility, and "
                "performs dry runs"
            ),
            agent_name="db-migrator",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success

    def test_data_validation_engine(self):
        """Scenario: Data validation engine."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that validates data against schemas, enforces business "
                "rules, handles validation errors, produces audit trails, and suggests fixes"
            ),
            agent_name="data-validator",
        )
        assert output.success

    def test_data_lineage_tracker(self):
        """Scenario: Data lineage tracking agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that tracks data lineage across systems, documents "
                "transformations, identifies dependencies, validates provenance, and "
                "generates lineage reports"
            ),
            agent_name="lineage-tracker",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success


class TestSecurityScenarios:
    """Scenarios for security-focused agents."""

    def test_vulnerability_scanner(self):
        """Scenario: Vulnerability scanning agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that scans code for security vulnerabilities, checks "
                "dependencies against known issues, performs static analysis, generates "
                "security reports, and suggests remediation"
            ),
            agent_name="vuln-scanner",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success

    def test_secrets_detector(self):
        """Scenario: Secrets detection agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that detects hardcoded secrets, scans repositories, "
                "monitors for leaked credentials, validates secure practices, and alerts "
                "on violations"
            ),
            agent_name="secrets-detector",
            agent_type=AgentType.MONITORING,
        )
        assert output.success

    def test_compliance_auditor(self):
        """Scenario: Compliance auditing agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that audits code against compliance standards, validates "
                "regulatory requirements, generates compliance reports, tracks violations, "
                "and suggests corrections"
            ),
            agent_name="compliance-auditor",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success

    def test_access_control_validator(self):
        """Scenario: Access control validator."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that validates access controls, audits permissions, "
                "detects over-privileged accounts, enforces least-privilege principle, "
                "and generates audit reports"
            ),
            agent_name="access-validator",
        )
        assert output.success


class TestInfrastructureScenarios:
    """Scenarios for infrastructure and DevOps agents."""

    def test_infrastructure_provisioner(self):
        """Scenario: Infrastructure provisioning agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that provisions cloud infrastructure, manages "
                "infrastructure-as-code, coordinates deployments, handles rollbacks, "
                "and maintains disaster recovery"
            ),
            agent_name="infra-provisioner",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success

    def test_deployment_orchestrator(self):
        """Scenario: Deployment orchestration agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that orchestrates deployments across environments, "
                "manages canary releases, monitors health, coordinates rollbacks, "
                "and manages traffic shifting"
            ),
            agent_name="deploy-orchestrator",
            agent_type=AgentType.COORDINATION,
        )
        assert output.success

    def test_performance_analyzer(self):
        """Scenario: Performance analysis agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that profiles application performance, identifies "
                "bottlenecks, suggests optimizations, tracks metrics, and generates "
                "performance reports"
            ),
            agent_name="perf-analyzer",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success

    def test_infrastructure_monitor(self):
        """Scenario: Infrastructure monitoring agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that monitors infrastructure health, detects anomalies, "
                "sends alerts, suggests remediation, and maintains historical trends"
            ),
            agent_name="infra-monitor",
            agent_type=AgentType.MONITORING,
        )
        assert output.success

    def test_cost_optimizer(self):
        """Scenario: Cloud cost optimization agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that analyzes cloud spending, identifies cost-saving "
                "opportunities, recommends resource optimizations, and tracks savings"
            ),
            agent_name="cost-optimizer",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success


class TestKnowledgeManagementScenarios:
    """Scenarios for knowledge and research agents."""

    def test_knowledge_curator(self):
        """Scenario: Knowledge management and curation."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that curates technical knowledge, maintains knowledge "
                "base, provides intelligent search, identifies gaps, and suggests new topics"
            ),
            agent_name="knowledge-curator",
            agent_type=AgentType.RESEARCH,
        )
        assert output.success

    def test_research_assistant(self):
        """Scenario: Research assistance agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that assists with research, gathers information from "
                "multiple sources, validates findings, synthesizes reports, and provides citations"
            ),
            agent_name="research-assistant",
            agent_type=AgentType.RESEARCH,
        )
        assert output.success

    def test_technical_writer(self):
        """Scenario: Technical writing assistance."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that assists with technical writing, maintains documentation "
                "consistency, suggests improvements, validates examples, and checks accuracy"
            ),
            agent_name="tech-writer",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success

    def test_incident_documenter(self):
        """Scenario: Incident documentation agent."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that documents incidents, tracks root causes, maintains "
                "incident history, identifies patterns, and suggests preventive measures"
            ),
            agent_name="incident-doc",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success


class TestAutomationScenarios:
    """Scenarios for automation and coordination agents."""

    def test_workflow_automation(self):
        """Scenario: Workflow automation agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that automates repetitive workflows, coordinates between "
                "systems, handles exceptions, maintains audit trails, and enables integration"
            ),
            agent_name="workflow-automator",
            agent_type=AgentType.EXECUTION,
        )
        assert output.success

    def test_incident_responder(self):
        """Scenario: Incident response coordination."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that coordinates incident response, alerts stakeholders, "
                "manages communication, tracks resolution, and maintains runbooks"
            ),
            agent_name="incident-responder",
            agent_type=AgentType.COORDINATION,
        )
        assert output.success

    def test_release_manager(self):
        """Scenario: Release management agent."""
        output = build_agent_from_requirements(
            description=(
                "Create an agent that manages releases, coordinates testing, manages "
                "changelog, validates release criteria, and coordinates announcements"
            ),
            agent_name="release-manager",
            agent_type=AgentType.COORDINATION,
        )
        assert output.success


class TestEdgeCaseScenarios:
    """Test edge cases and challenging scenarios."""

    def test_highly_ambiguous_requirement(self):
        """Scenario: Highly ambiguous requirement."""
        output = build_agent_from_requirements(
            description="Build something that processes stuff and does things",
            agent_name="ambiguous-agent",
        )
        # Should not crash, generate clarifications
        assert output is not None
        assert len(output.clarifications) > 0 or output.profile is not None

    def test_contradictory_requirements(self):
        """Scenario: Contradictory requirements."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that is lightweight and feature-rich, ultra-fast but "
                "thoroughly comprehensive, minimal yet advanced"
            ),
            agent_name="contradictory-agent",
        )
        # Should handle gracefully
        assert output is not None

    def test_very_broad_requirement(self):
        """Scenario: Very broad requirement."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that can do anything with any data and integrate with "
                "any system using any technology"
            ),
            agent_name="uber-agent",
        )
        assert output is not None

    def test_extremely_technical_requirement(self):
        """Scenario: Extremely technical specialized requirement."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent specialized in quantum computing that understands recent "
                "quantum algorithms, can analyze quantum circuit diagrams, understands "
                "quantum error correction, and can design quantum-classical hybrids"
            ),
            agent_name="quantum-agent",
            agent_type=AgentType.RESEARCH,
        )
        assert output is not None

    def test_minimal_requirement(self):
        """Scenario: Minimal requirement."""
        output = build_agent_from_requirements(
            description="Agent",
            agent_name="minimal-agent",
        )
        # Should not crash
        assert output is not None

    def test_requirement_with_constraints_only(self):
        """Scenario: Requirement with constraints but no purpose."""
        output = build_agent_from_requirements(
            description=(
                "Must not modify files, must complete in 30 seconds, must not use "
                "more than 512MB memory, must validate all outputs"
            ),
            agent_name="constraint-agent",
        )
        # Should handle gracefully
        assert output is not None

    def test_requirement_with_multiple_agent_types(self):
        """Scenario: Requirement mentioning multiple agent types."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that analyzes code like an analysis agent, executes "
                "commands like an execution agent, researches solutions like a research "
                "agent, and coordinates with other systems like a coordination agent"
            ),
            agent_name="multi-type-agent",
        )
        assert output is not None

    def test_requirement_with_circular_dependencies(self):
        """Scenario: Requirement with circular dependencies."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent A that depends on agent B, agent B depends on agent C, "
                "and agent C depends on agent A"
            ),
            agent_name="circular-agent",
        )
        # Should detect or handle gracefully
        assert output is not None


class TestComplexityScenarios:
    """Test scenarios with varying complexity levels."""

    def test_simple_agent_requirement(self):
        """Scenario: Simple, straightforward requirement."""
        output = build_agent_from_requirements(
            description="Build an agent that reads files and counts lines",
            agent_name="simple-agent",
        )
        assert output.success

    def test_moderate_complexity_requirement(self):
        """Scenario: Moderate complexity requirement."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that reads Python files, analyzes code structure, "
                "checks for common issues, and generates a report"
            ),
            agent_name="moderate-agent",
        )
        assert output.success

    def test_high_complexity_requirement(self):
        """Scenario: High complexity requirement."""
        output = build_agent_from_requirements(
            description=(
                "Build a comprehensive code review agent that analyzes Python code "
                "for quality metrics, security vulnerabilities, performance issues, "
                "and maintainability. It must validate inputs, handle various file types, "
                "integrate with external services, maintain performance metrics, support "
                "customizable rules, handle edge cases, and generate detailed reports with "
                "actionable recommendations and tracking of improvements over time"
            ),
            agent_name="complex-agent",
            agent_type=AgentType.ANALYSIS,
        )
        assert output.success

    def test_expert_domain_requirement(self):
        """Scenario: Expert domain-specific requirement."""
        output = build_agent_from_requirements(
            description=(
                "Build an agent that specializes in machine learning operations (MLOps), "
                "understands model training pipelines, can evaluate model performance metrics, "
                "manages model versioning and registry, handles data drift detection, "
                "orchestrates retraining workflows, ensures reproducibility, validates model "
                "quality gates, and maintains audit trails for compliance"
            ),
            agent_name="mlops-agent",
            agent_type=AgentType.COORDINATION,
        )
        assert output is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
