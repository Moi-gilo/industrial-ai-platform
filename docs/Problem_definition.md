1. Determine the bearing condition based on bearing vibration signals.

2. Input: 12 kHz drive-end vibration signals.

   Output: normal, inner race fault, ball fault, or outer race fault.

3. Original recordings are long and vary in length.

   Models usually require fixed-length inputs.

   Windowing constructs multiple fixed-length samples from each recording.

   Windowing also supports segment-by-segment processing in online monitoring.

4. Prevent data leakage, because otherwise the model may memorize the original experiment instead of learning to identify faults.

5. Data limitations:
   The faults were artificially introduced.

   The data were collected from laboratory equipment rather than real-world industrial machinery.

   The variety of equipment, sensors, and operating conditions is limited.

   Creating more windows does not create more independent experiments.