# Esquema de datos (borrador)

Inspirado en el PDF de Contact Center (IDs `conversation_id` / turnos / outcome).

## `conversations.jsonl` (una fila = un contacto)

```json
{
  "conversation_id": "c-014",
  "channel": "voz",
  "language": "es",
  "agent_version": "v2",
  "started_at": "2026-10-18T10:02:00-03:00",
  "duration_sec": 240,
  "outcome": "resolved_autonomous",
  "recontact_7d": false,
  "gold_topic": "facturacion",
  "turns": [
    {"turn_id": "t-01", "speaker": "customer", "text": "Hola, me cobraron dos veces la factura de octubre."},
    {"turn_id": "t-02", "speaker": "agent", "text": "Puedo ayudarte a revisar el cobro duplicado."}
  ]
}
```

### Valores de `outcome`

| Valor | Significado gerencial |
|---|---|
| `resolved_autonomous` | Resolución autónoma con evidencia simulada |
| `derived_human` | Derivación a humano |
| `unconfirmed` | Sin evidencia de resultado |
| `abandoned` | Abandono / corte |

### Taxonomía `gold_topic`

`facturacion` | `cambios_de_plan` | `soporte_tecnico` | `otros`

## Particiones

Archivos en `data/processed/`:

- `train.jsonl` / `val.jsonl` / `test.jsonl`
- Separación **por `conversation_id`** (nunca turnos del mismo contacto en train y test).
