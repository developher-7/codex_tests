"""
Dataset utilities for Telecom financial and operational KPIs.

Implements schema guidance from ``EstruturaDadosTelecom_v3`` including
period normalization, unit conversion and CSV ingestion helpers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Literal

import pandas as pd


KPI_MACRO = Literal[
    "Receita_Servicos",
    "EBITDA",
    "Capex",
    "Opex",
    "OpCF",
    "Acessos",
    "Churn",
    "ARPU",
    "Cobertura",
]

PLANTA = Literal["Móvel", "Fixa", "N/A"]
TECNOLOGIA = Literal["4G", "5G", "FTTH", "FTTC", "N/A"]
UNIDADE_MEDIDA = Literal[
    "BRL_Milhoes",
    "Milhares_Acessos",
    "BRL_Reais",
    "Percentual",
    "Cidades",
]
PLAYER = Literal["Vivo", "Tim", "Claro", "Oi"]


@dataclass(frozen=True)
class ValorNormalizado:
    valor: float
    unidade_medida: UNIDADE_MEDIDA


class EstruturaDadosTelecom_v3:
    """
    Estrutura para padronização de datasets financeiros e operacionais.

    - Normaliza períodos no formato ``YYYY-QQ``.
    - Converte unidades para o padrão de referência.
    - Disponibiliza helper para leitura de múltiplos arquivos CSV.
    """

    @staticmethod
    def schema_final() -> dict:
        return {
            "Player": "Literal['Vivo', 'Tim', 'Claro', 'Oi']",
            "Periodo_Ref": "str (Format: 'YYYY-QQ', ex: '2024-1Q')",
            "KPI_Macro": "Literal['Receita_Servicos', 'EBITDA', 'Capex', 'Opex', 'OpCF', 'Acessos', 'Churn', 'ARPU', 'Cobertura']",
            "Planta": "Literal['Móvel', 'Fixa', 'N/A']",
            "Tecnologia": "Literal['4G', '5G', 'FTTH', 'FTTC', 'N/A']",
            "Valor": "float (Numérico puro)",
            "Unidade_Medida": "Literal['BRL_Milhoes', 'Milhares_Acessos', 'BRL_Reais', 'Percentual', 'Cidades']",
        }

    @staticmethod
    def normalize_period(periodo: str) -> str:
        """
        Converte entradas como ``1T23`` ou ``2023-1T`` para ``2023-1Q``.
        Mantém o formato padronizado se já estiver correto.
        """

        if not isinstance(periodo, str):
            raise TypeError("Periodo_Ref deve ser texto")

        trimmed = periodo.strip()
        regex = re.compile(r"^(?P<year>\d{4}|\d{2})[-/]?(?P<quarter>[1-4])[TQ]$")
        match = regex.match(trimmed)
        if match:
            year = match.group("year")
            year_full = f"20{year}" if len(year) == 2 else year
            return f"{year_full}-{match.group('quarter')}Q"

        regex_pt = re.compile(r"^(?P<quarter>[1-4])T(?P<year>\d{2}|\d{4})$")
        match_pt = regex_pt.match(trimmed)
        if match_pt:
            year = match_pt.group("year")
            year_full = f"20{year}" if len(year) == 2 else year
            return f"{year_full}-{match_pt.group('quarter')}Q"

        raise ValueError(f"Período inválido: {periodo}")

    @staticmethod
    def normalize_valor(valor: float, unidade: str) -> ValorNormalizado:
        """
        Converte valores para a unidade padrão esperada.

        Exemplos: ``R$ Mil`` -> divide por 1000 e retorna ``BRL_Milhoes``.
        """

        unit_map = {
            "R$ Mil": (1 / 1000, "BRL_Milhoes"),
            "R$ Milhões": (1.0, "BRL_Milhoes"),
            "Reais": (1.0, "BRL_Reais"),
            "Acessos": (1.0 / 1000, "Milhares_Acessos"),
            "Milhares_Acessos": (1.0, "Milhares_Acessos"),
            "%": (1.0, "Percentual"),
            "Percentual": (1.0, "Percentual"),
            "Cidades": (1.0, "Cidades"),
        }

        if unidade not in unit_map:
            raise ValueError(f"Unidade de medida desconhecida: {unidade}")

        fator, unidade_destino = unit_map[unidade]
        valor_normalizado = float(valor) * fator
        return ValorNormalizado(valor_normalizado, unidade_destino)  # type: ignore[arg-type]

    def processar_arquivos(self, arquivos_csv: Iterable[str]) -> pd.DataFrame:
        """
        Lê múltiplos arquivos CSV, aplica normalizações e retorna dataframe
        consolidado com o schema final.
        """

        frames = []
        for caminho in arquivos_csv:
            df = pd.read_csv(caminho)
            frames.append(self._normalizar_dataframe(df))

        if not frames:
            return pd.DataFrame(columns=list(self.schema_final().keys()))

        return pd.concat(frames, ignore_index=True)

    def _normalizar_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        required_cols = {
            "Player",
            "Periodo_Ref",
            "KPI_Macro",
            "Planta",
            "Tecnologia",
            "Valor",
            "Unidade_Medida",
        }
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Colunas ausentes no CSV: {sorted(missing)}")

        df = df.copy()
        df["Periodo_Ref"] = df["Periodo_Ref"].apply(self.normalize_period)

        def _convert(row):
            normalizado = self.normalize_valor(row["Valor"], row["Unidade_Medida"])
            row["Valor"] = normalizado.valor
            row["Unidade_Medida"] = normalizado.unidade_medida
            return row

        df = df.apply(_convert, axis=1)
        return df

    def regras_de_negocio(self, kpi_macro: KPI_MACRO) -> dict:
        if kpi_macro in ["EBITDA", "Capex", "Opex", "OpCF"]:
            return {"Planta": "N/A", "Tecnologia": "N/A", "Obs": "Valores corporativos totais."}
        if kpi_macro == "Receita_Servicos":
            return {"Planta": "Obrigatório (Móvel/Fixa) ou 'Consolidado'", "Tecnologia": "N/A"}
        if kpi_macro == "Acessos":
            return {"Planta": "Obrigatório", "Tecnologia": "Se disponível (ex: FTTH, 4G), senão 'Total'"}
        if kpi_macro == "Cobertura":
            return {"Planta": "Móvel", "Tecnologia": "Obrigatório (4G/5G)", "Unidade": "Cidades"}
        return {}


__all__ = [
    "EstruturaDadosTelecom_v3",
    "KPI_MACRO",
    "PLANTA",
    "TECNOLOGIA",
    "UNIDADE_MEDIDA",
    "PLAYER",
    "ValorNormalizado",
]
