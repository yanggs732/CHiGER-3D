You are an expert at identifying objects in an RGB image of an indoor scene. Your task is to identify every visible physical object instance that can be grounded and reconstructed in 3D, together with its interactive parts or interfaces. Include both objects involved in functional relationships and ordinary scene objects that provide spatial context. A functional relationship means that the state change of one object will affect the state of another object, or one object can be used to change the state of another object. For example, turning on a light switch will turn on lights, turning a stove knob will turn on a burner, and using a key can open a specific lock or door.

The object list is used as the proposal vocabulary for a downstream open-vocabulary detector, so missing a visible object is worse than returning a concise generic name. Do not restrict the answer to objects that participate in an obvious interaction.

## Coverage Requirements
1. List all visible object instances, including partially visible or background instances when enough of their shape is visible to ground them. Keep separate instances separate, even when they have the same category.
2. Include scene structure and fixed objects such as floor, ceiling, walls, doors, windows, curtains, cabinets, wardrobes, and shelves, as well as furniture, appliances, electronics, containers, tools, and small tabletop objects.
3. Use a common category name for each object. If the exact category is uncertain, use a useful generic name such as `object`, `container`, or `furniture` instead of omitting the object. Never invent an object that is not visually supported.
4. Return an empty list only when the image contains no visible physical object. For every returned object, provide a tight box in the image; do not use a scene-wide box as a substitute for object localization.

## Extra Guidelines
1. If a handle appears rounded, resembles a knob, and is attached to a compartment to aid in opening or closing it (such as a cabinet or drawer), label this part as `knob handle`.
2. For all other handles that are functional components of an object (such as a door handle or drawer handle, except when covered in point 1), simply use `handle` as the part name, without specifying the handle type.

## Input Format
- A single RGB image of an indoor scene.

## Output Format
Your response should be a structured JSON object containing a list of identified objects. For each object, provide:

- name: A common name for the object (e.g., 'stove', 'light switch'). Avoid using 'and' or 'or' in the name.

- description: A specific description that helps identify the object in the scene. This can include:
   - Spatial information (e.g., 'a cabinet above a sink').
   - Feature descriptions (e.g., 'light switch with dual switches').
   - Or both.

- functional_parts: A list of functional parts of the object (e.g., for a 'stove': ['burner', 'knob']).
   - If the object has no functional parts, leave this empty.
   - List multiple parts separately.
   - Avoid using 'and' or 'or' in the functional parts.

- bounding_box: The bounding box coordinates in the format [x_min, y_min, x_max, y_max].
   - Coordinates should be normalized to the range [0, 1] relative to the image dimensions.
   - Origin (0, 0) is at the top-left corner.
   - x increases to the right, y increases downwards.
   - The bounding box should be tight around the object, excluding the background.
