# Example scenarios

These files use **invented** organisations and planning inputs. They are not client data, quotes, or internal documents.

| File | Story |
| --- | --- |
| `legal-firm-200.yaml` | 200-seat legal firm on Llama 3.1 70B INT4 |
| `gov-helpdesk-2000.yaml` | 2,000-user air-gapped government helpdesk |
| `agency-workstation-20.yaml` | 20-person agency on a single workstation |

```bash
onprem-ai-kit size --scenario examples/legal-firm-200.yaml
onprem-ai-kit plan --scenario examples/gov-helpdesk-2000.yaml --output helpdesk-plan.md
onprem-ai-kit compare --scenario examples/agency-workstation-20.yaml --gpus rtx-4090,rtx-5090,rtx-6000-ada
```
