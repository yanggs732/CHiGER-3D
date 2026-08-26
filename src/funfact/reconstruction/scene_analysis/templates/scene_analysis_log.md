# Scene Analysis - step {{ step }}

### Objects Detected
{% if objects %}
{% for obj in objects %}
**{{ loop.index }}. {{ obj.name }}**
- **Description:** {{ obj.description }}
{% if obj.functional_parts %}
- **Functional Parts:** {{ obj.functional_parts | join(', ') }}
{% endif %}
{% endfor %}

{% else %}
None

{% endif %}

---